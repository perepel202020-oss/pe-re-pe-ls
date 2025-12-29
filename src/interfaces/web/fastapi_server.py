"""
FastAPI сервер для веб-интерфейса самосовершенствующейся системы.
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import uvicorn
import logging

from ...core.self_reflection.system_introspector import SystemIntrospector
from ...core.evolution.code_evolution import CodeEvolution
from ...services.intent_understanding.intent_classifier import IntentClassifier
from ...services.knowledge_graph.query_engine import KnowledgeQueryEngine
from ...utils.monitoring.metrics import MetricsCollector

logger = logging.getLogger(__name__)


# Модели запросов и ответов
class EvolutionRequest(BaseModel):
    code: str
    objective: str = "Optimize for performance and readability"
    population_size: int = 10
    max_iterations: int = 20
    mutation_rate: float = 0.3


class EvolutionResponse(BaseModel):
    request_id: str
    status: str
    best_code: str
    fitness_score: float
    improvement: float
    time_elapsed: float
    iterations: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IntentRequest(BaseModel):
    text: str
    context: Optional[Dict[str, Any]] = None


class KnowledgeQuery(BaseModel):
    query: str
    depth: int = 2
    limit: int = 10


class SystemStatus(BaseModel):
    status: str
    health_score: float
    components: Dict[str, str]
    metrics: Dict[str, float]
    timestamp: datetime


class WebSocketMessage(BaseModel):
    type: str
    data: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)


class ConnectionManager:
    """Менеджер WebSocket соединений."""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.connection_data: Dict[WebSocket, Dict] = {}
    
    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections.append(websocket)
        self.connection_data[websocket] = {
            'client_id': client_id,
            'connected_at': datetime.now(),
            'message_count': 0
        }
        logger.info(f"Client {client_id} connected")
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            client_id = self.connection_data[websocket]['client_id']
            self.active_connections.remove(websocket)
            del self.connection_data[websocket]
            logger.info(f"Client {client_id} disconnected")
    
    async def send_personal_message(self, 
                                  message: str, 
                                  websocket: WebSocket):
        await websocket.send_text(message)
        if websocket in self.connection_data:
            self.connection_data[websocket]['message_count'] += 1
    
    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)
    
    async def broadcast_json(self, data: Dict[str, Any]):
        message = json.dumps(data, default=str)
        await self.broadcast(message)
    
    def get_connection_stats(self) -> Dict[str, Any]:
        return {
            'active_connections': len(self.active_connections),
            'connections': [
                {
                    'client_id': data['client_id'],
                    'connected_at': data['connected_at'].isoformat(),
                    'message_count': data['message_count']
                }
                for data in self.connection_data.values()
            ]
        }


# Глобальные компоненты системы
system_introspector: Optional[SystemIntrospector] = None
code_evolution: Optional[CodeEvolution] = None
intent_classifier: Optional[IntentClassifier] = None
knowledge_engine: Optional[KnowledgeQueryEngine] = None
metrics_collector: Optional[MetricsCollector] = None
connection_manager = ConnectionManager()

# Асинхронный контекст жизненного цикла
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управление жизненным циклом приложения."""
    # Запуск
    logger.info("Starting PE-RE-PE-LS system...")
    
    # Инициализация компонентов
    global system_introspector, code_evolution, intent_classifier
    global knowledge_engine, metrics_collector
    
    system_introspector = SystemIntrospector()
    code_evolution = CodeEvolution()
    intent_classifier = IntentClassifier()
    knowledge_engine = KnowledgeQueryEngine()
    metrics_collector = MetricsCollector()
    
    # Инициализация компонентов
    await intent_classifier.initialize()
    await knowledge_engine.initialize()
    
    # Запуск фоновых задач
    background_tasks = set()
    
    # Задача мониторинга системы
    monitoring_task = asyncio.create_task(
        system_introspector.continuous_monitoring(interval=30)
    )
    background_tasks.add(monitoring_task)
    monitoring_task.add_done_callback(background_tasks.discard)
    
    # Задача сбора метрик
    metrics_task = asyncio.create_task(
        metrics_collector.continuous_collection(interval=10)
    )
    background_tasks.add(metrics_task)
    metrics_task.add_done_callback(background_tasks.discard)
    
    logger.info("System startup completed")
    
    yield
    
    # Завершение работы
    logger.info("Shutting down PE-RE-PE-LS system...")
    
    # Отмена фоновых задач
    for task in background_tasks:
        task.cancel()
    
    # Ожидание завершения задач
    if background_tasks:
        await asyncio.gather(*background_tasks, return_exceptions=True)
    
    logger.info("System shutdown completed")


# Создание FastAPI приложения
app = FastAPI(
    title="PE-RE-PE-LS Self-Evolving AI System",
    description="Autonomous self-improving artificial intelligence system",
    version="1.0.0",
    lifespan=lifespan
)

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Монтирование статических файлов (если есть)
# app.mount("/static", StaticFiles(directory="static"), name="static")


# Роуты API
@app.get("/", response_class=HTMLResponse)
async def root():
    """Корневая страница с информацией о системе."""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>PE-RE-PE-LS Self-Evolving AI</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .container {
                background: rgba(255, 255, 255, 0.1);
                backdrop-filter: blur(10px);
                border-radius: 20px;
                padding: 40px;
                margin: 20px 0;
            }
            h1 {
                text-align: center;
                font-size: 3em;
                margin-bottom: 20px;
            }
            .stats {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 20px;
                margin: 30px 0;
            }
            .stat-card {
                background: rgba(255, 255, 255, 0.2);
                padding: 20px;
                border-radius: 10px;
                text-align: center;
            }
            .endpoints {
                margin-top: 40px;
            }
            .endpoint {
                background: rgba(255, 255, 255, 0.1);
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
                font-family: monospace;
            }
            a {
                color: #4ade80;
                text-decoration: none;
            }
            a:hover {
                text-decoration: underline;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧠 PE-RE-PE-LS</h1>
            <h2>Self-Evolving Artificial Intelligence System</h2>
            
            <div class="stats">
                <div class="stat-card">
                    <h3>🚀 Status</h3>
                    <p id="status">Initializing...</p>
                </div>
                <div class="stat-card">
                    <h3>📊 Health Score</h3>
                    <p id="health">0.0</p>
                </div>
                <div class="stat-card">
                    <h3>🔗 Connections</h3>
                    <p id="connections">0</p>
                </div>
                <div class="stat-card">
                    <h3>⚡ Evolution Runs</h3>
                    <p id="evolutions">0</p>
                </div>
            </div>
            
            <div class="endpoints">
                <h3>📡 Available Endpoints:</h3>
                <div class="endpoint">
                    <strong>GET</strong> <a href="/api/health">/api/health</a> - System health check
                </div>
                <div class="endpoint">
                    <strong>GET</strong> <a href="/api/status">/api/status</a> - Detailed system status
                </div>
                <div class="endpoint">
                    <strong>POST</strong> <a href="/docs#/default/evolve_code_api_evolve_post">/api/evolve</a> - Code evolution
                </div>
                <div class="endpoint">
                    <strong>POST</strong> <a href="/docs#/default/classify_intent_api_intent_classify_post">/api/intent/classify</a> - Intent classification
                </div>
                <div class="endpoint">
                    <strong>GET</strong> <a href="/docs">/docs</a> - Interactive API documentation
                </div>
                <div class="endpoint">
                    <strong>GET</strong> <a href="/ws">/ws</a> - WebSocket endpoint
                </div>
            </div>
            
            <div style="margin-top: 40px; text-align: center;">
                <p>💡 This system continuously learns and improves itself through evolutionary algorithms and metacognition.</p>
                <p>🔄 Real-time monitoring and self-optimization are enabled by default.</p>
            </div>
        </div>
        
        <script>
            async function updateStats() {
                try {
                    const response = await fetch('/api/health');
                    const data = await response.json();
                    
                    document.getElementById('status').textContent = data.status;
                    document.getElementById('health').textContent = data.health_score.toFixed(2);
                    document.getElementById('connections').textContent = data.active_connections || 0;
                    document.getElementById('evolutions').textContent = data.evolution_runs || 0;
                } catch (error) {
                    console.error('Failed to update stats:', error);
                }
            }
            
            // Обновление статистики каждые 5 секунд
            updateStats();
            setInterval(updateStats, 5000);
            
            // WebSocket подключение для реальных обновлений
            const ws = new WebSocket(`ws://${window.location.host}/ws`);
            
            ws.onmessage = function(event) {
                const data = JSON.parse(event.data);
                if (data.type === 'system_update') {
                    updateStats();
                }
            };
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/api/health")
async def health_check():
    """Проверка здоровья системы."""
    try:
        # Получение статуса от интроспектора
        if system_introspector:
            health_score = await system_introspector.get_system_health_score()
            
            # Статус системы
            if health_score > 0.8:
                status = "healthy"
            elif health_score > 0.5:
                status = "degraded"
            else:
                status = "critical"
        else:
            health_score = 0.0
            status = "initializing"
        
        # Статистика подключений
        connection_stats = connection_manager.get_connection_stats()
        
        return {
            "status": status,
            "health_score": health_score,
            "timestamp": datetime.now().isoformat(),
            "version": "1.0.0",
            "active_connections": connection_stats['active_connections'],
            "evolution_runs": code_evolution.current_iteration if code_evolution else 0,
            "components": {
                "introspector": "active" if system_introspector else "inactive",
                "evolution": "active" if code_evolution else "inactive",
                "classifier": "active" if intent_classifier else "inactive",
                "knowledge_engine": "active" if knowledge_engine else "inactive"
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status")
async def system_status():
    """Подробный статус системы."""
    try:
        if not system_introspector:
            raise HTTPException(status_code=503, detail="System not initialized")
        
        # Получение интроспекции
        introspection = await system_introspector.introspect()
        
        # Статистика компонентов
        classifier_stats = (
            intent_classifier.get_statistics() 
            if intent_classifier 
            else {}
        )
        
        evolution_stats = (
            code_evolution.get_statistics() 
            if code_evolution 
            else {}
        )
        
        # Сбор метрик
        metrics = {}
        if metrics_collector:
            latest_metrics = await metrics_collector.get_latest_metrics()
            metrics = {
                "cpu_percent": latest_metrics.get("cpu_percent", 0),
                "memory_percent": latest_metrics.get("memory_percent", 0),
                "response_time_ms": latest_metrics.get("response_time_ms", 0),
                "throughput_rps": latest_metrics.get("throughput_rps", 0)
            }
        
        return SystemStatus(
            status=introspection.system_state.value,
            health_score=await system_introspector.get_system_health_score(),
            components={
                "introspector": introspection.system_state.value,
                "evolution": evolution_stats.get("status", "unknown"),
                "classifier": "active" if intent_classifier else "inactive",
                "knowledge_engine": "active" if knowledge_engine else "inactive"
            },
            metrics=metrics,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/evolve", response_model=EvolutionResponse)
async def evolve_code(request: EvolutionRequest):
    """Эволюционное улучшение кода."""
    try:
        if not code_evolution:
            raise HTTPException(status_code=503, detail="Evolution engine not available")
        
        # Генерация ID запроса
        request_id = str(uuid.uuid4())
        
        logger.info(f"Starting evolution request {request_id}")
        
        # Настройка параметров эволюции
        code_evolution.population_size = request.population_size
        code_evolution.max_iterations = request.max_iterations
        code_evolution.mutation_rate = request.mutation_rate
        
        # Запуск эволюции
        result = await code_evolution.run_evolution(
            request.code,
            context={"objective": request.objective}
        )
        
        # Подготовка ответа
        response = EvolutionResponse(
            request_id=request_id,
            status=result.status.value,
            best_code=result.best_individual.code,
            fitness_score=result.best_individual.fitness_score,
            improvement=result.improvement,
            time_elapsed=result.time_elapsed,
            iterations=result.iteration,
            metadata={
                "population_size": len(result.population),
                "fitness_history": result.fitness_history,
                "mutations_applied": result.best_individual.mutations_applied
            }
        )
        
        # Рассылка уведомления через WebSocket
        await connection_manager.broadcast_json({
            "type": "evolution_completed",
            "request_id": request_id,
            "fitness_score": result.best_individual.fitness_score,
            "improvement": result.improvement,
            "timestamp": datetime.now().isoformat()
        })
        
        logger.info(f"Evolution request {request_id} completed successfully")
        
        return response
        
    except Exception as e:
        logger.error(f"Evolution failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/intent/classify")
async def classify_intent(request: IntentRequest):
    """Классификация намерения из текста."""
    try:
        if not intent_classifier:
            raise HTTPException(status_code=503, detail="Intent classifier not available")
        
        result = await intent_classifier.classify(
            request.text, 
            context=request.context
        )
        
        return {
            "text": result.text,
            "intent": result.intent_type.value,
            "confidence": result.confidence,
            "confidence_level": result.confidence_level.value,
            "entities": result.entities,
            "alternatives": [
                {"intent": intent.value, "confidence": confidence}
                for intent, confidence in result.alternatives
            ],
            "metadata": result.metadata
        }
        
    except Exception as e:
        logger.error(f"Intent classification failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/knowledge/query")
async def query_knowledge(request: KnowledgeQuery):
    """Запрос к графу знаний."""
    try:
        if not knowledge_engine:
            raise HTTPException(status_code=503, detail="Knowledge engine not available")
        
        result = await knowledge_engine.query(
            request.query,
            depth=request.depth,
            limit=request.limit
        )
        
        return {
            "query": request.query,
            "results": result,
            "count": len(result),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Knowledge query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/metrics")
async def get_metrics():
    """Получение метрик системы."""
    try:
        if not metrics_collector:
            raise HTTPException(status_code=503, detail="Metrics collector not available")
        
        metrics = await metrics_collector.get_all_metrics()
        
        return {
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics,
            "summary": await metrics_collector.get_summary()
        }
        
    except Exception as e:
        logger.error(f"Metrics retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/evolution/stats")
async def get_evolution_stats():
    """Получение статистики эволюционного движка."""
    try:
        if not code_evolution:
            raise HTTPException(status_code=503, detail="Evolution engine not available")
        
        stats = code_evolution.get_statistics()
        
        return {
            "evolution_stats": stats,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Evolution stats retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint для реальных обновлений."""
    client_id = str(uuid.uuid4())
    
    await connection_manager.connect(websocket, client_id)
    
    try:
        # Отправка приветственного сообщения
        welcome_message = WebSocketMessage(
            type="connection_established",
            data={
                "client_id": client_id,
                "message": "Connected to PE-RE-PE-LS system",
                "timestamp": datetime.now().isoformat(),
                "system_status": "active"
            }
        )
        await websocket.send_json(welcome_message.dict())
        
        # Регулярные обновления системы
        async def send_system_updates():
            while True:
                try:
                    if system_introspector:
                        health_score = await system_introspector.get_system_health_score()
                        
                        update_message = WebSocketMessage(
                            type="system_update",
                            data={
                                "health_score": health_score,
                                "timestamp": datetime.now().isoformat(),
                                "active_connections": len(
                                    connection_manager.active_connections
                                )
                            }
                        )
                        await websocket.send_json(update_message.dict())
                    
                    await asyncio.sleep(10)  # Отправка каждые 10 секунд
                    
                except Exception as e:
                    logger.error(f"Failed to send system update: {e}")
                    break
        
        # Запуск задачи обновлений
        update_task = asyncio.create_task(send_system_updates())
        
        # Обработка входящих сообщений
        while True:
            try:
                data = await websocket.receive_text()
                
                # Обработка сообщения
                try:
                    message_data = json.loads(data)
                    message_type = message_data.get("type", "unknown")
                    
                    # Логирование входящего сообщения
                    logger.info(
                        f"WebSocket message from {client_id}: "
                        f"{message_type}"
                    )
                    
                    # Обработка команд
                    if message_type == "ping":
                        response = WebSocketMessage(
                            type="pong",
                            data={"received_at": datetime.now().isoformat()}
                        )
                        await websocket.send_json(response.dict())
                    
                    elif message_type == "get_status":
                        if system_introspector:
                            introspection = await system_introspector.introspect()
                            response = WebSocketMessage(
                                type="status_response",
                                data={
                                    "system_state": introspection.system_state.value,
                                    "health_score": await system_introspector.get_system_health_score(),
                                    "bottlenecks": introspection.bottlenecks,
                                    "recommendations": introspection.recommendations
                                }
                            )
                            await websocket.send_json(response.dict())
                    
                    elif message_type == "start_evolution":
                        # Здесь можно запустить эволюцию через WebSocket
                        response = WebSocketMessage(
                            type="evolution_started",
                            data={
                                "message": "Evolution started via WebSocket",
                                "request_id": str(uuid.uuid4())
                            }
                        )
                        await websocket.send_json(response.dict())
                
                except json.JSONDecodeError:
                    error_response = WebSocketMessage(
                        type="error",
                        data={"message": "Invalid JSON format"}
                    )
                    await websocket.send_json(error_response.dict())
                
            except WebSocketDisconnect:
                logger.info(f"Client {client_id} disconnected")
                break
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
                break
        
        # Отмена задачи обновлений
        update_task.cancel()
        
    except Exception as e:
        logger.error(f"WebSocket connection error: {e}")
    finally:
        connection_manager.disconnect(websocket)


@app.get("/api/ws/stats")
async def get_websocket_stats():
    """Получение статистики WebSocket соединений."""
    stats = connection_manager.get_connection_stats()
    
    return {
        "websocket_stats": stats,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/stream/updates")
async def stream_updates():
    """Server-Sent Events поток обновлений системы."""
    async def event_generator():
        last_update = datetime.now()
        
        while True:
            try:
                # Проверка обновлений каждую секунду
                await asyncio.sleep(1)
                
                if system_introspector:
                    current_time = datetime.now()
                    
                    # Отправка обновления каждые 5 секунд
                    if (current_time - last_update).total_seconds() >= 5:
                        health_score = await system_introspector.get_system_health_score()
                        
                        event_data = {
                            "event": "system_update",
                            "data": {
                                "health_score": health_score,
                                "timestamp": current_time.isoformat(),
                                "active_connections": len(
                                    connection_manager.active_connections
                                )
                            }
                        }
                        
                        yield f"data: {json.dumps(event_data)}\n\n"
                        last_update = current_time
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"SSE error: {e}")
                break
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# Обработчики ошибок
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.now().isoformat(),
            "path": request.url.path
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "timestamp": datetime.now().isoformat(),
            "path": request.url.path
        }
    )


# Фоновые задачи
@app.on_event("startup")
async def startup_event():
    """Действия при запуске приложения."""
    logger.info("PE-RE-PE-LS Web Interface is starting up...")
    
    # Регистрация метрик
    if metrics_collector:
        await metrics_collector.register_custom_metric(
            "http_requests_total",
            "Total HTTP requests",
            labels={"endpoint": ""}
        )
        await metrics_collector.register_custom_metric(
            "websocket_messages_total",
            "Total WebSocket messages",
            labels={"type": ""}
        )


@app.on_event("shutdown")
async def shutdown_event():
    """Действия при завершении работы приложения."""
    logger.info("PE-RE-PE-LS Web Interface is shutting down...")


# Запуск сервера
if __name__ == "__main__":
    uvicorn.run(
        "fastapi_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )