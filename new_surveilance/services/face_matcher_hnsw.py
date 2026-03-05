#!/usr/bin/env python3
"""
Optimized Face Matching Strategy using pgvector HNSW Index

Features:
- HNSW index for fast vector similarity search
- In-memory embedding cache with TTL
- Batch processing for efficiency
- Configurable similarity thresholds
- Performance metrics and monitoring
"""

import asyncio
import logging
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from enum import Enum

from sqlalchemy import select, text, func, Float
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from db.db import AsyncSessionLocal
from models import Employee, KnownFace, AttendanceLog, Camera

logger = logging.getLogger(__name__)


class SimilarityMetric(Enum):
    """Vector distance metrics supported by pgvector."""
    COSINE = "<=>"          # Cosine distance (1 - cosine similarity)
    EUCLIDEAN = "<->"       # Euclidean (L2) distance
    INNER_PRODUCT = "<#>"   # Inner product (best for normalized vectors)


@dataclass
class FaceMatch:
    """Result of a face matching operation."""
    employee_id: int
    employee_name: str
    known_face_id: int
    similarity_score: float  # 0-100 (0=no match, 100=perfect match)
    distance: float          # Raw distance from pgvector
    matched_at: datetime


class EmbeddingCache:
    """
    LRU-style cache for embeddings with TTL.
    Reduces DB queries for frequently accessed employees.
    """
    def __init__(self, ttl_seconds: int = 3600, max_size: int = 1000):
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self.cache: Dict[int, Tuple[List[List[float]], datetime]] = {}
        self.access_count: Dict[int, int] = {}
    
    def get(self, employee_id: int) -> Optional[List[List[float]]]:
        """Get embeddings from cache if valid."""
        if employee_id not in self.cache:
            return None
        
        embeddings, created_at = self.cache[employee_id]
        
        # Check TTL
        if datetime.now() - created_at > timedelta(seconds=self.ttl_seconds):
            del self.cache[employee_id]
            if employee_id in self.access_count:
                del self.access_count[employee_id]
            return None
        
        self.access_count[employee_id] = self.access_count.get(employee_id, 0) + 1
        return embeddings
    
    def set(self, employee_id: int, embeddings: List[List[float]]):
        """Set embeddings in cache."""
        if len(self.cache) >= self.max_size:
            # Evict least accessed
            lru_key = min(self.access_count, key=self.access_count.get)
            del self.cache[lru_key]
            del self.access_count[lru_key]
        
        self.cache[employee_id] = (embeddings, datetime.now())
        self.access_count[employee_id] = 0
    
    def clear(self):
        """Clear the cache."""
        self.cache.clear()
        self.access_count.clear()
    
    def stats(self) -> Dict:
        """Get cache statistics."""
        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "ttl_seconds": self.ttl_seconds,
            "total_accesses": sum(self.access_count.values())
        }


class FaceMatcherHNSW:
    """
    High-performance face matching using pgvector with HNSW index.
    
    Strategy:
    1. Create HNSW index for O(log n) search
    2. Cache frequently accessed embeddings in memory
    3. Use pgvector's native distance operators
    4. Batch process multiple faces
    5. Track matches in AttendanceLog
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.65,  # 65% similarity = match
        metric: SimilarityMetric = SimilarityMetric.COSINE,
        cache_ttl: int = 3600,
        enable_caching: bool = True
    ):
        """
        Initialize the matcher.
        
        Args:
            similarity_threshold: Min similarity (0-1) to consider a match
            metric: Distance metric for comparison
            cache_ttl: Cache TTL in seconds
            enable_caching: Whether to use embedding cache
        """
        self.similarity_threshold = similarity_threshold
        self.metric = metric
        self.enable_caching = enable_caching
        self.cache = EmbeddingCache(ttl_seconds=cache_ttl) if enable_caching else None
        self.stats = {
            "db_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "matches_found": 0
        }
    
    async def create_hnsw_index(self, db: AsyncSession) -> bool:
        """
        Create HNSW index on known_faces.embedding for fast similarity search.
        
        HNSW Configuration:
        - m=16: number of bi-directional links created (default 16)
        - ef_construction=64: size of dynamic candidate list (default 64)
        
        Trade-offs:
        - Higher m/ef_construction = better quality, slower indexing
        - Lower m/ef_construction = faster indexing, slightly worse quality
        
        Args:
            db: AsyncSession for DB connection
            
        Returns:
            True if index created/exists, False on error
        """
        try:
            # Check if index already exists
            result = await db.execute(
                text("""
                    SELECT 1 FROM pg_indexes 
                    WHERE tablename = 'known_faces' 
                    AND indexname = 'idx_known_faces_embedding_hnsw'
                """)
            )
            
            if result.scalar():
                logger.info("HNSW index already exists on known_faces.embedding")
                return True
            
            # Create HNSW index
            # Note: Requires pgvector >= 0.5.0 and PostgreSQL >= 11
            await db.execute(
                text("""
                    CREATE INDEX idx_known_faces_embedding_hnsw 
                    ON known_faces 
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m=16, ef_construction=64)
                """)
            )
            await db.commit()
            logger.info("HNSW index created successfully on known_faces.embedding")
            return True
        
        except Exception as e:
            logger.error(f"Error creating HNSW index: {e}")
            await db.rollback()
            return False
    
    async def analyze_index(self, db: AsyncSession) -> Dict:
        """Get HNSW index statistics and performance info."""
        try:
            result = await db.execute(
                text("""
                    SELECT 
                        schemaname,
                        tablename,
                        indexname,
                        idx_scan as index_scans,
                        idx_tup_read as tuples_read,
                        idx_tup_fetch as tuples_fetched
                    FROM pg_stat_user_indexes
                    WHERE indexname = 'idx_known_faces_embedding_hnsw'
                """)
            )
            row = result.first()
            
            if row:
                return {
                    "index_name": row[2],
                    "scans": row[3],
                    "tuples_read": row[4],
                    "tuples_fetched": row[5]
                }
            return {}
        except Exception as e:
            logger.warning(f"Could not retrieve index stats: {e}")
            return {}
    
    async def match_face(
        self,
        query_embedding: np.ndarray,
        db: AsyncSession,
        camera_id: Optional[int] = None,
        top_k: int = 1,
        return_all: bool = False
    ) -> List[FaceMatch]:
        """
        Find the best matching employee(s) for a face embedding using HNSW.
        
        Query uses pgvector's <=> operator (cosine distance):
        - Lower distance = better match
        - Converts to similarity: similarity = 1 - distance
        
        Args:
            query_embedding: Face embedding (numpy array, shape (512,))
            db: AsyncSession
            camera_id: Optional camera_id to filter results
            top_k: Number of top matches to return
            return_all: If True, return all matches above threshold
            
        Returns:
            List of FaceMatch objects sorted by similarity (descending)
        """
        try:
            # Normalize embedding to a list of floats (accept numpy arrays or python lists)
            if hasattr(query_embedding, "tolist"):
                embedding_list = [float(x) for x in query_embedding.tolist()]
            elif isinstance(query_embedding, list):
                embedding_list = [float(x) for x in query_embedding]
            else:
                # Fallback: try to iterate and cast
                embedding_list = [float(x) for x in query_embedding]

            # Basic validation: ensure non-empty and reasonable length
            if not embedding_list:
                logger.warning("Empty embedding provided to match_face")
                return []

            # If your embeddings are 512-d, validate and warn if mismatched
            EXPECTED_DIM = 512
            if len(embedding_list) != EXPECTED_DIM:
                logger.warning(
                    f"Embedding dimension mismatch: expected {EXPECTED_DIM}, got {len(embedding_list)}."
                )
                # Don't fail hard — return no matches to avoid false positives
                return []

            # Build a PostgreSQL vector literal: [v1,v2,...]
            vector_literal = "[" + ",".join(str(float(x)) for x in embedding_list) + "]"

            # Pick operator based on metric
            if self.metric == SimilarityMetric.COSINE:
                op = "<=>"  # cosine distance
            elif self.metric == SimilarityMetric.EUCLIDEAN:
                op = "<->"  # euclidean distance
            else:
                op = "<#>"  # inner product

            # Build SQL expressions for similarity (1 - distance) and raw distance
            similarity_text = f"1 - (embedding {op} '{vector_literal}'::vector)"
            distance_text = f"(embedding {op} '{vector_literal}'::vector)"

            similarity_expr = text(similarity_text)
            distance_expr = text(distance_text)

            # Build the query
            query = select(
                Employee.id,
                Employee.full_name,
                KnownFace.id,
                func.cast(similarity_expr, Float).label("similarity"),
                func.cast(distance_expr, Float).label("distance")
            ).join(
                KnownFace, KnownFace.employee_id == Employee.id
            ).where(
                Employee.is_active == True
            ).order_by(
                text(distance_text)
            ).limit(top_k * 2)  # Get more candidates to filter
            
            self.stats["db_queries"] += 1
            result = await db.execute(query)
            rows = result.fetchall()
            logger.debug(f"HNSW query returned {len(rows)} candidates")
            
            matches: List[FaceMatch] = []
            
            for row in rows:
                try:
                    employee_id = row[0]
                    employee_name = row[1]
                    known_face_id = row[2]
                    similarity = float(row[3]) if row[3] is not None else None
                    distance = float(row[4]) if row[4] is not None else None
                except Exception:
                    logger.exception("Error parsing DB row for match candidate, skipping")
                    continue

                # If similarity/distance are None, skip
                if similarity is None or distance is None:
                    continue

                # similarity from DB should already be (1 - distance)
                similarity_pct = max(min(similarity, 1.0), -1.0) * 100  # clamp to [-100,100]

                logger.debug(
                    f"Candidate: emp={employee_id}, known_face={known_face_id}, "
                    f"distance={distance:.6f}, similarity={similarity_pct:.2f}%"
                )

                # Filter by threshold
                if similarity_pct >= (self.similarity_threshold * 100):
                    match = FaceMatch(
                        employee_id=employee_id,
                        employee_name=employee_name,
                        known_face_id=known_face_id,
                        similarity_score=similarity_pct,
                        distance=distance,
                        matched_at=datetime.now()
                    )
                    matches.append(match)

                    if not return_all and len(matches) >= top_k:
                        break
            
            if matches:
                self.stats["matches_found"] += len(matches)
            
            logger.info(
                f"Face matching query: {len(rows)} candidates, {len(matches)} matches above threshold"
            )
            
            return matches
        
        except Exception as e:
            logger.error(f"Error matching face with HNSW: {e}", exc_info=True)
            return []
    
    async def match_batch(
        self,
        query_embeddings: List[np.ndarray],
        db: AsyncSession,
        top_k: int = 1
    ) -> Dict[int, List[FaceMatch]]:
        """
        Match multiple faces efficiently.
        
        Args:
            query_embeddings: List of face embeddings
            db: AsyncSession
            top_k: Top K matches per embedding
            
        Returns:
            Dict mapping embedding index to list of matches
        """
        results = {}
        
        for idx, embedding in enumerate(query_embeddings):
            matches = await self.match_face(
                embedding,
                db,
                top_k=top_k
            )
            results[idx] = matches
        
        return results
    
    async def log_attendance(
        self,
        match: FaceMatch,
        camera_id: int,
        db: AsyncSession,
        image_path: Optional[str] = None
    ) -> bool:
        """
        Log a successful face match to AttendanceLog table.
        
        Args:
            match: FaceMatch result
            camera_id: Camera that captured the match
            db: AsyncSession
            image_path: Optional path to snapshot image
            
        Returns:
            True if logged successfully
        """
        try:
            attendance_log = AttendanceLog(
                employee_id=match.employee_id,
                camera_id=camera_id,
                timestamp=match.matched_at,
                confidence_score=match.similarity_score,
                image_snapshot_path=image_path
            )
            
            db.add(attendance_log)
            await db.commit()
            
            logger.info(
                f"Logged attendance: {match.employee_name} "
                f"(score: {match.similarity_score:.2f}%)"
            )
            return True
        
        except Exception as e:
            logger.error(f"Error logging attendance: {e}")
            await db.rollback()
            return False
    
    async def load_all_employee_embeddings(
        self,
        db: AsyncSession
    ) -> Dict[int, List[np.ndarray]]:
        """
        Load all active employee embeddings into memory.
        Useful for batch operations or when HNSW queries are slow.
        
        Args:
            db: AsyncSession
            
        Returns:
            Dict mapping employee_id to list of embeddings
        """
        try:
            query = select(
                Employee.id,
                KnownFace.embedding
            ).join(
                KnownFace, KnownFace.employee_id == Employee.id
            ).where(
                Employee.is_active == True
            )
            
            result = await db.execute(query)
            rows = result.fetchall()
            
            embeddings_dict: Dict[int, List[np.ndarray]] = {}
            
            for employee_id, embedding in rows:
                if employee_id not in embeddings_dict:
                    embeddings_dict[employee_id] = []
                embeddings_dict[employee_id].append(np.array(embedding))
            
            logger.info(f"Loaded embeddings for {len(embeddings_dict)} active employees")
            return embeddings_dict
        
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            return {}
    
    def get_stats(self) -> Dict:
        """Get performance statistics."""
        stats = self.stats.copy()
        if self.cache:
            stats["cache"] = self.cache.stats()
        return stats
    
    def reset_stats(self):
        """Reset statistics counters."""
        self.stats = {
            "db_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "matches_found": 0
        }


# ============================================================================
# INTEGRATION WITH FaceTracker
# ============================================================================

class OptimizedFaceTracker:
    """
    Enhanced FaceTracker using HNSW for DB-backed face matching.
    Replaces in-memory cosine_similarity with pgvector HNSW queries.
    """
    
    def __init__(
        self,
        config,
        event_manager,
        attendance_manager,
        notification_broadcast_func=None,
        similarity_threshold: float = 0.65
    ):
        """Initialize with HNSW matcher instead of file-based embeddings."""
        self.config = config
        self.event_manager = event_manager
        self.attendance_manager = attendance_manager
        self.notification_broadcast_func = notification_broadcast_func
        
        # Replace file-based embeddings with HNSW matcher
        self.matcher = FaceMatcherHNSW(
            similarity_threshold=similarity_threshold,
            enable_caching=True
        )
        
        # Still need face analyzer for detection/embedding extraction
        from surveillance_core import FaceAnalysisModule
        self.face_analyzer = FaceAnalysisModule(config)
    
    async def initialize_hnsw(self, db: AsyncSession) -> bool:
        """Create HNSW index on startup."""
        return await self.matcher.create_hnsw_index(db)
    
    async def process_frame_with_hnsw(
        self,
        frame: np.ndarray,
        db: AsyncSession,
        camera_id: int
    ) -> np.ndarray:
        """
        Process frame using HNSW for face matching.
        
        Instead of loading embeddings from disk, query pgvector.
        """
        import cv2
        import asyncio
        
        if frame is None or not frame.any():
            return frame
        
        current_time = datetime.now()
        
        # Extract faces and embeddings
        faces = await asyncio.get_event_loop().run_in_executor(
            None,
            self.face_analyzer.get_faces,
            frame
        )
        
        # Match each face against DB using HNSW
        for face in faces:
            embedding = np.array(face.embedding)
            
            # Query pgvector HNSW index
            matches = await self.matcher.match_face(
                embedding,
                db,
                camera_id=camera_id,
                top_k=1
            )
            
            if matches:
                match = matches[0]
                # Draw on frame
                left, top, right, bottom = map(int, face.bbox)
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 102), 2)
                cv2.putText(
                    frame,
                    f"{match.employee_name} ({match.similarity_score:.1f}%)",
                    (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 102),
                    2
                )
                
                # Log attendance
                await self.matcher.log_attendance(match, camera_id, db)
        
        return frame


# ============================================================================
# BEST PRACTICES & RECOMMENDATIONS
# ============================================================================

"""
BEST STRATEGY FOR FACE MATCHING WITH HNSW:

1. INDEX CREATION:
   ✓ Use HNSW with m=16, ef_construction=64 (good balance)
   ✓ Index is automatically used for <=> operator queries
   ✓ Create on app startup: await matcher.create_hnsw_index(db)

2. SIMILARITY THRESHOLD:
   ✓ Set to 0.65-0.75 (65-75% similarity) for face matching
   ✓ Lower = more false positives, Higher = more false negatives
   ✓ Tune based on your environment and requirements

3. QUERY OPTIMIZATION:
   ✓ Use pgvector's native <=> operator (cosine distance)
   ✓ Filter by is_active=True to reduce search space
   ✓ Get top_k candidates first, then filter by threshold
   ✓ Avoid SELECT * - get only needed columns

4. CACHING STRATEGY:
   ✓ Cache frequently accessed embeddings (LRU + TTL)
   ✓ Especially useful for employees clocking in/out
   ✓ TTL=3600s (1 hour) good balance for most use cases
   ✓ Clear cache during midnight for fresh embeddings

5. BATCH PROCESSING:
   ✓ For multi-face frames, match in parallel
   ✓ Use asyncio tasks instead of sequential queries
   ✓ Reduces latency on multi-face detections

6. PERFORMANCE MONITORING:
   ✓ Track DB queries, cache hits/misses
   ✓ Monitor HNSW index stats (pg_stat_user_indexes)
   ✓ Vacuum analyze known_faces regularly
   ✓ Check query execution plans: EXPLAIN ANALYZE

7. HARDWARE CONSIDERATIONS:
   ✓ HNSW uses memory - ensure sufficient shared_buffers
   ✓ PostgreSQL work_mem should be high for large result sets
   ✓ SSD storage recommended for index files

8. SCALING:
   ✓ HNSW scales to millions of embeddings
   ✓ For 1M+ employees, consider partitioning by department
   ✓ Can add partial indexes: WHERE is_active = TRUE

9. REAL-TIME CONSIDERATIONS:
   ✓ Video: match in separate thread/process
   ✓ Don't block video capture on DB queries
   ✓ Use asyncio for non-blocking DB operations
   ✓ Consider connection pooling (SQLAlchemy AsyncSession with pool)

10. FALLBACK STRATEGY:
    ✓ If HNSW unavailable, fallback to sequential scan
    ✓ Implement both: fast path (HNSW) + slow path (full scan)
    ✓ Log when falling back for monitoring
"""
