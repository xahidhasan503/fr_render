from db.db import AsyncSessionLocal
# Dependency
async def get_db():
    async with AsyncSessionLocal() as session:
        yield session