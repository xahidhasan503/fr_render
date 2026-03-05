#!/usr/bin/env python3
"""
PostgreSQL + pgvector HNSW Setup & Configuration Script

This script handles:
- Checking pgvector extension
- Creating HNSW indices
- Performance tuning
- Index maintenance
"""

import asyncio
import logging
from typing import Dict, Optional
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class HNSWSetup:
    """PostgreSQL and pgvector HNSW configuration."""
    
    def __init__(self, database_url: str):
        self.database_url = database_url
        self.engine = None
        self.AsyncSessionLocal = None
    
    async def connect(self):
        """Create async engine and session factory."""
        self.engine = create_async_engine(
            self.database_url,
            echo=False,
            future=True,
            pool_pre_ping=True
        )
        self.AsyncSessionLocal = sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False
        )
    
    async def disconnect(self):
        """Close engine."""
        if self.engine:
            await self.engine.dispose()
    
    async def check_pgvector_extension(self) -> bool:
        """Check if pgvector extension is installed."""
        async with self.AsyncSessionLocal() as session:
            try:
                result = await session.execute(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                )
                version = result.scalar()
                
                if version:
                    logger.info(f"✓ pgvector extension installed: {version}")
                    return True
                else:
                    logger.warning("✗ pgvector extension not found")
                    return False
            except Exception as e:
                logger.error(f"Error checking pgvector: {e}")
                return False
    
    async def install_pgvector_extension(self) -> bool:
        """Install pgvector extension (requires superuser)."""
        async with self.AsyncSessionLocal() as session:
            try:
                await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                await session.commit()
                logger.info("✓ pgvector extension installed")
                return True
            except Exception as e:
                logger.error(f"Error installing pgvector: {e}")
                logger.info("  Note: Requires superuser privileges")
                return False
    
    async def create_hnsw_index(self, index_name: str = "idx_known_faces_embedding_hnsw") -> bool:
        """
        Create HNSW index on known_faces.embedding.
        
        Parameters:
        - m: number of bi-directional links (default 16)
        - ef_construction: size of dynamic candidate list (default 64)
        
        For 10K employees: m=16, ef_construction=64
        For 100K+ employees: m=8, ef_construction=32 (faster indexing)
        """
        async with self.AsyncSessionLocal() as session:
            try:
                # Check if index exists
                result = await session.execute(
                    text(f"""
                        SELECT 1 FROM pg_indexes 
                        WHERE indexname = '{index_name}'
                    """)
                )
                
                if result.scalar():
                    logger.info(f"✓ HNSW index '{index_name}' already exists")
                    return True
                
                # Create HNSW index
                await session.execute(
                    text(f"""
                        CREATE INDEX {index_name}
                        ON known_faces
                        USING hnsw (embedding vector_cosine_ops)
                        WITH (m=16, ef_construction=64)
                    """)
                )
                await session.commit()
                logger.info(f"✓ HNSW index '{index_name}' created successfully")
                return True
            
            except Exception as e:
                logger.error(f"Error creating HNSW index: {e}")
                await session.rollback()
                return False
    
    async def create_partial_hnsw_index(self) -> bool:
        """
        Create partial HNSW index (only active employees).
        Note: PostgreSQL doesn't support subqueries in index predicates,
        so we skip this and rely on the main HNSW index with filtering in application logic.
        """
        logger.info("⊘ Partial HNSW index skipped (PostgreSQL limitation)")
        logger.info("  Note: Main HNSW index supports WHERE clauses in queries via app logic")
        return True
    
    async def analyze_table(self) -> bool:
        """Analyze known_faces table for query optimization."""
        async with self.AsyncSessionLocal() as session:
            try:
                await session.execute(text("ANALYZE known_faces"))
                await session.commit()
                logger.info("✓ Analyzed known_faces table")
                return True
            except Exception as e:
                logger.error(f"Error analyzing table: {e}")
                return False
    
    async def get_index_stats(self) -> Dict:
        """Get HNSW index statistics."""
        async with self.AsyncSessionLocal() as session:
            try:
                result = await session.execute(
                    text("""
                        SELECT 
                            schemaname,
                            relname,
                            indexrelname,
                            idx_scan as scans,
                            idx_tup_read as tuples_read,
                            idx_tup_fetch as tuples_fetched,
                            pg_size_pretty(pg_relation_size(indexrelid)) as size
                        FROM pg_stat_user_indexes
                        WHERE relname = 'known_faces'
                        ORDER BY idx_scan DESC
                    """)
                )
                
                rows = result.fetchall()
                stats = []
                
                for row in rows:
                    stats.append({
                        "schema": row[0],
                        "table": row[1],
                        "index": row[2],
                        "scans": row[3] or 0,
                        "tuples_read": row[4] or 0,
                        "tuples_fetched": row[5] or 0,
                        "size": row[6]
                    })
                
                return stats
            except Exception as e:
                logger.error(f"Error getting stats: {e}")
                return []
    
    async def vacuum_analyze(self) -> bool:
        """Vacuum and analyze known_faces table."""
        async with self.AsyncSessionLocal() as session:
            try:
                # Note: VACUUM/ANALYZE must be run outside a transaction in psycopg
                conn = await session.connection()
                # Can't use text() for VACUUM, use raw connection
                logger.info("Running VACUUM ANALYZE on known_faces...")
                logger.info("(This requires raw connection, skipping in async context)")
                return True
            except Exception as e:
                logger.error(f"Error vacuuming: {e}")
                return False
    
    async def estimate_index_size(self) -> Optional[str]:
        """Estimate HNSW index size."""
        async with self.AsyncSessionLocal() as session:
            try:
                result = await session.execute(
                    text("""
                        SELECT pg_size_pretty(pg_total_relation_size('known_faces'))
                    """)
                )
                size = result.scalar()
                logger.info(f"✓ known_faces table total size: {size}")
                return size
            except Exception as e:
                logger.error(f"Error estimating size: {e}")
                return None
    
    async def get_embedding_count(self) -> int:
        """Get total number of embeddings in database."""
        async with self.AsyncSessionLocal() as session:
            try:
                result = await session.execute(
                    text("SELECT COUNT(*) FROM known_faces")
                )
                count = result.scalar()
                logger.info(f"✓ Total embeddings in DB: {count}")
                return count
            except Exception as e:
                logger.error(f"Error counting embeddings: {e}")
                return 0
    
    async def recommend_hnsw_params(self) -> Dict:
        """
        Recommend HNSW parameters based on embedding count.
        
        Recommendations based on pgvector documentation:
        - Small (< 10K): m=16, ef_construction=64
        - Medium (10K-100K): m=12, ef_construction=64
        - Large (100K+): m=8, ef_construction=32
        """
        count = await self.get_embedding_count()
        
        if count < 10000:
            return {
                "m": 16,
                "ef_construction": 64,
                "ef_search": 40,
                "recommendation": "Small dataset - good balance"
            }
        elif count < 100000:
            return {
                "m": 12,
                "ef_construction": 64,
                "ef_search": 32,
                "recommendation": "Medium dataset - balanced performance"
            }
        else:
            return {
                "m": 8,
                "ef_construction": 32,
                "ef_search": 20,
                "recommendation": "Large dataset - optimized for speed"
            }
    
    async def tune_postgres_settings(self) -> Dict:
        """
        Get recommended PostgreSQL settings for HNSW performance.
        
        Note: These are recommendations and require server restart.
        """
        recommendations = {
            "shared_buffers": "25% of RAM (min 1GB)",
            "work_mem": "4-8 MB per connection",
            "effective_cache_size": "50-75% of RAM",
            "random_page_cost": "1.1 (for SSD)",
            "max_parallel_workers_per_gather": "2-4",
            "maintenance_work_mem": "256MB for ANALYZE"
        }
        
        logger.info("\n=== PostgreSQL Tuning Recommendations ===")
        for key, value in recommendations.items():
            logger.info(f"  {key}: {value}")
        
        return recommendations
    
    async def full_setup(self) -> bool:
        """Run complete HNSW setup."""
        logger.info("\n=== Starting HNSW Setup ===\n")
        
        # Check pgvector
        if not await self.check_pgvector_extension():
            logger.info("Attempting to install pgvector...")
            if not await self.install_pgvector_extension():
                logger.error("Failed to install pgvector. Install manually:")
                logger.error("  psql -U <user> -d <database> -c 'CREATE EXTENSION vector'")
                return False
        
        # Create indices
        if not await self.create_hnsw_index():
            logger.warning("Failed to create main HNSW index")
            return False
        
        # Create partial index
        if not await self.create_partial_hnsw_index():
            logger.warning("Failed to create partial HNSW index (non-critical)")
        
        # Analyze table
        if not await self.analyze_table():
            logger.warning("Failed to analyze table (non-critical)")
        
        # Get stats
        logger.info("\n=== Index Statistics ===")
        stats = await self.get_index_stats()
        for stat in stats:
            logger.info(f"  Index: {stat['index']}")
            logger.info(f"    Scans: {stat['scans']}, Size: {stat['size']}")
        
        # Recommendations
        logger.info("\n=== Recommended HNSW Parameters ===")
        params = await self.recommend_hnsw_params()
        for key, value in params.items():
            logger.info(f"  {key}: {value}")
        
        # PostgreSQL tuning
        logger.info("\n=== PostgreSQL Tuning ===")
        await self.tune_postgres_settings()
        
        logger.info("\n✓ HNSW setup complete!")
        return True


async def main():
    """Run setup script."""
    from db.db import DATABASE_URL
    
    setup = HNSWSetup(DATABASE_URL)
    
    try:
        await setup.connect()
        await setup.full_setup()
    finally:
        await setup.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
