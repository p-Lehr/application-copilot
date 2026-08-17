from fastapi import FastAPI

from application_agent.api.exception_handlers import register_exception_handlers
from application_agent.api.routers.analyses import router as analyses_router
from application_agent.api.routers.health import router as health_router

app = FastAPI(
    title="Application Agent API",
    version="0.1.0",
)

register_exception_handlers(app)

app.include_router(health_router)
app.include_router(analyses_router)
