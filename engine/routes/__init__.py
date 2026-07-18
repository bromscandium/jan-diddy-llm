from engine.routes import data, health, inference

routers = [health.router, inference.router, data.router]
