"""
Системный интроспектор для самомониторинга и анализа состояния системы.
"""

import asyncio
import json
import psutil
import gc
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import logging
from enum import Enum

from pydantic import BaseModel, Field
import numpy as np

logger = logging.getLogger(__name__)


class SystemState(str, Enum):
    """Состояния системы."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    RECOVERING = "recovering"
    EVOLVING = "evolving"


class ResourceMetrics(BaseModel):
    """Метрики ресурсов."""
    cpu_percent: float = Field(..., ge=0, le=100)
    memory_percent: float = Field(..., ge=0, le=100)
    memory_available_gb: float = Field(..., ge=0)
    disk_usage_percent: float = Field(..., ge=0, le=100)
    network_io_sent_mb: float = Field(..., ge=0)
    network_io_recv_mb: float = Field(..., ge=0)
    open_files: int = Field(..., ge=0)
    threads: int = Field(..., ge=0)


class PerformanceMetrics(BaseModel):
    """Метрики производительности."""
    response_time_ms: float = Field(..., ge=0)
    throughput_rps: float = Field(..., ge=0)
    error_rate: float = Field(..., ge=0, le=1)
    success_rate: float = Field(..., ge=0, le=1)
    latency_p95_ms: float = Field(..., ge=0)
    queue_length: int = Field(..., ge=0)


@dataclass
class IntrospectionResult:
    """Результат интроспекции."""
    timestamp: datetime
    system_state: SystemState
    resource_metrics: ResourceMetrics
    performance_metrics: PerformanceMetrics
    bottlenecks: List[str]
    recommendations: List[str]
    confidence_score: float
    metadata: Dict[str, Any]


class SystemIntrospector:
    """Интроспектор системы."""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.history: List[IntrospectionResult] = []
        self.anomalies_detected: List[Dict] = []
        self.metrics_window = self.config.get('metrics_window', 100)
        self.health_threshold = self.config.get('health_threshold', 0.8)
        
    async def collect_metrics(self) -> Dict[str, Any]:
        """Сбор метрик системы."""
        try:
            # Сбор метрик ресурсов
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            net_io = psutil.net_io_counters()
            
            resource_metrics = ResourceMetrics(
                cpu_percent=cpu_percent,
                memory_percent=memory.percent,
                memory_available_gb=memory.available / (1024**3),
                disk_usage_percent=disk.percent,
                network_io_sent_mb=net_io.bytes_sent / (1024**2),
                network_io_recv_mb=net_io.bytes_recv / (1024**2),
                open_files=len(psutil.Process().open_files()),
                threads=psutil.Process().num_threads()
            )
            
            # Сбор метрик производительности
            performance_metrics = await self._collect_performance_metrics()
            
            return {
                'resource_metrics': resource_metrics,
                'performance_metrics': performance_metrics
            }
            
        except Exception as e:
            logger.error(f"Error collecting metrics: {e}")
            raise
    
    async def _collect_performance_metrics(self) -> PerformanceMetrics:
        """Сбор метрик производительности."""
        # Здесь будет реальная логика сбора метрик
        # Пока используем заглушку
        return PerformanceMetrics(
            response_time_ms=100.0,
            throughput_rps=50.0,
            error_rate=0.01,
            success_rate=0.99,
            latency_p95_ms=200.0,
            queue_length=0
        )
    
    async def analyze_bottlenecks(self, metrics: Dict) -> List[str]:
        """Анализ узких мест."""
        bottlenecks = []
        
        resource_metrics = metrics['resource_metrics']
        performance_metrics = metrics['performance_metrics']
        
        # Проверка CPU
        if resource_metrics.cpu_percent > 80:
            bottlenecks.append("High CPU usage detected")
        
        # Проверка памяти
        if resource_metrics.memory_percent > 85:
            bottlenecks.append("High memory usage detected")
        
        # Проверка диска
        if resource_metrics.disk_usage_percent > 90:
            bottlenecks.append("High disk usage detected")
        
        # Проверка производительности
        if performance_metrics.response_time_ms > 500:
            bottlenecks.append("High response time detected")
        
        if performance_metrics.error_rate > 0.05:
            bottlenecks.append("High error rate detected")
        
        return bottlenecks
    
    async def generate_recommendations(self, 
                                     bottlenecks: List[str]) -> List[str]:
        """Генерация рекомендаций по оптимизации."""
        recommendations = []
        
        for bottleneck in bottlenecks:
            if "CPU" in bottleneck:
                recommendations.extend([
                    "Consider scaling CPU resources",
                    "Optimize CPU-intensive operations",
                    "Implement caching for expensive computations"
                ])
            elif "memory" in bottleneck.lower():
                recommendations.extend([
                    "Implement memory caching",
                    "Optimize data structures",
                    "Consider memory profiling"
                ])
            elif "disk" in bottleneck.lower():
                recommendations.extend([
                    "Clean up temporary files",
                    "Implement data compression",
                    "Consider storage optimization"
                ])
            elif "response time" in bottleneck.lower():
                recommendations.extend([
                    "Optimize database queries",
                    "Implement request batching",
                    "Consider CDN for static content"
                ])
        
        return list(set(recommendations))
    
    async def calculate_confidence(self, 
                                 metrics: Dict, 
                                 bottlenecks: List[str]) -> float:
        """Расчет уровня уверенности системы."""
        base_confidence = 0.9
        
        # Снижаем уверенность при наличии узких мест
        if bottlenecks:
            base_confidence -= len(bottlenecks) * 0.1
        
        # Дополнительные факторы
        if metrics['performance_metrics'].error_rate > 0.1:
            base_confidence -= 0.2
        
        if metrics['resource_metrics'].cpu_percent > 90:
            base_confidence -= 0.15
        
        # Гарантируем границы
        return max(0.1, min(1.0, base_confidence))
    
    async def determine_system_state(self, 
                                   metrics: Dict, 
                                   bottlenecks: List[str]) -> SystemState:
        """Определение состояния системы."""
        if not bottlenecks:
            return SystemState.HEALTHY
        
        critical_count = sum(1 for b in bottlenecks 
                           if any(word in b.lower() 
                                  for word in ['critical', 'error', 'failed']))
        
        if critical_count > 0:
            return SystemState.CRITICAL
        elif len(bottlenecks) > 2:
            return SystemState.DEGRADED
        else:
            return SystemState.DEGRADED
    
    async def introspect(self) -> IntrospectionResult:
        """Основной метод интроспекции."""
        try:
            # Сбор метрик
            metrics = await self.collect_metrics()
            
            # Анализ узких мест
            bottlenecks = await self.analyze_bottlenecks(metrics)
            
            # Генерация рекомендаций
            recommendations = await self.generate_recommendations(bottlenecks)
            
            # Расчет уверенности
            confidence = await self.calculate_confidence(metrics, bottlenecks)
            
            # Определение состояния
            system_state = await self.determine_system_state(metrics, bottlenecks)
            
            # Создание результата
            result = IntrospectionResult(
                timestamp=datetime.now(),
                system_state=system_state,
                resource_metrics=metrics['resource_metrics'],
                performance_metrics=metrics['performance_metrics'],
                bottlenecks=bottlenecks,
                recommendations=recommendations,
                confidence_score=confidence,
                metadata={
                    'version': '1.0.0',
                    'component': 'system_introspector'
                }
            )
            
            # Сохранение в историю
            self.history.append(result)
            if len(self.history) > self.metrics_window:
                self.history = self.history[-self.metrics_window:]
            
            logger.info(f"Introspection completed. State: {system_state}")
            
            return result
            
        except Exception as e:
            logger.error(f"Introspection failed: {e}")
            raise
    
    async def get_system_health_score(self) -> float:
        """Получение общего показателя здоровья системы."""
        if not self.history:
            return 1.0
        
        recent_results = self.history[-10:]  # Последние 10 результатов
        
        scores = []
        for result in recent_results:
            base_score = result.confidence_score
            
            # Штрафы за узкие места
            penalty = len(result.bottlenecks) * 0.1
            
            # Бонусы за хорошую производительность
            bonus = 0.0
            if result.performance_metrics.success_rate > 0.95:
                bonus += 0.05
            if result.performance_metrics.response_time_ms < 100:
                bonus += 0.03
            
            final_score = max(0.1, min(1.0, base_score - penalty + bonus))
            scores.append(final_score)
        
        return float(np.mean(scores))
    
    async def generate_report(self, 
                            output_format: str = 'json') -> str:
        """Генерация отчета."""
        if not self.history:
            return "No introspection data available"
        
        latest = self.history[-1]
        
        if output_format == 'json':
            return json.dumps({
                'timestamp': latest.timestamp.isoformat(),
                'system_state': latest.system_state.value,
                'health_score': await self.get_system_health_score(),
                'resource_metrics': latest.resource_metrics.dict(),
                'performance_metrics': latest.performance_metrics.dict(),
                'bottlenecks': latest.bottlenecks,
                'recommendations': latest.recommendations,
                'confidence_score': latest.confidence_score,
                'history_size': len(self.history)
            }, indent=2)
        else:
            # Текстовый формат
            report_lines = [
                "System Introspection Report",
                "=" * 40,
                f"Timestamp: {latest.timestamp}",
                f"System State: {latest.system_state.value}",
                f"Health Score: {await self.get_system_health_score():.2f}",
                f"Confidence: {latest.confidence_score:.2f}",
                "",
                "Resource Metrics:",
                f"  CPU: {latest.resource_metrics.cpu_percent:.1f}%",
                f"  Memory: {latest.resource_metrics.memory_percent:.1f}%",
                f"  Disk: {latest.resource_metrics.disk_usage_percent:.1f}%",
                "",
                "Performance Metrics:",
                f"  Response Time: {latest.performance_metrics.response_time_ms:.1f}ms",
                f"  Throughput: {latest.performance_metrics.throughput_rps:.1f} rps",
                f"  Error Rate: {latest.performance_metrics.error_rate:.3f}",
                f"  Success Rate: {latest.performance_metrics.success_rate:.3f}",
            ]
            
            if latest.bottlenecks:
                report_lines.extend(["", "Bottlenecks:"])
                for bottleneck in latest.bottlenecks:
                    report_lines.append(f"  • {bottleneck}")
            
            if latest.recommendations:
                report_lines.extend(["", "Recommendations:"])
                for recommendation in latest.recommendations:
                    report_lines.append(f"  • {recommendation}")
            
            return "\n".join(report_lines)
    
    async def detect_anomalies(self) -> List[Dict]:
        """Обнаружение аномалий в работе системы."""
        anomalies = []
        
        if len(self.history) < 2:
            return anomalies
        
        recent_results = self.history[-5:]  # Последние 5 результатов
        
        # Анализ трендов
        cpu_trend = [r.resource_metrics.cpu_percent for r in recent_results]
        memory_trend = [r.resource_metrics.memory_percent for r in recent_results]
        
        # Проверка резких скачков
        if len(cpu_trend) >= 3:
            if abs(cpu_trend[-1] - cpu_trend[-2]) > 30:  # Скачок на 30%
                anomalies.append({
                    'type': 'cpu_spike',
                    'severity': 'high',
                    'description': f'CPU usage spike: {cpu_trend[-2]:.1f}% -> {cpu_trend[-1]:.1f}%',
                    'timestamp': datetime.now()
                })
        
        if len(memory_trend) >= 3:
            if abs(memory_trend[-1] - memory_trend[-2]) > 20:  # Скачок на 20%
                anomalies.append({
                    'type': 'memory_spike',
                    'severity': 'medium',
                    'description': f'Memory usage spike: {memory_trend[-2]:.1f}% -> {memory_trend[-1]:.1f}%',
                    'timestamp': datetime.now()
                })
        
        # Проверка деградации производительности
        response_times = [r.performance_metrics.response_time_ms 
                         for r in recent_results]
        if len(response_times) >= 3:
            if response_times[-1] > response_times[0] * 1.5:  # Увеличилось на 50%
                anomalies.append({
                    'type': 'performance_degradation',
                    'severity': 'high',
                    'description': f'Response time increased by {response_times[-1]/response_times[0]*100-100:.1f}%',
                    'timestamp': datetime.now()
                })
        
        self.anomalies_detected.extend(anomalies)
        return anomalies
    
    async def continuous_monitoring(self, interval: int = 60):
        """Непрерывный мониторинг системы."""
        logger.info(f"Starting continuous monitoring with interval {interval}s")
        
        try:
            while True:
                try:
                    result = await self.introspect()
                    
                    # Проверка аномалий
                    anomalies = await self.detect_anomalies()
                    if anomalies:
                        logger.warning(f"Detected {len(anomalies)} anomalies")
                        for anomaly in anomalies:
                            logger.warning(f"Anomaly: {anomaly['description']}")
                    
                    # Если состояние критическое - действия
                    if result.system_state == SystemState.CRITICAL:
                        logger.critical("CRITICAL SYSTEM STATE DETECTED!")
                        # Здесь можно добавить автоматические действия по восстановлению
                    
                except Exception as e:
                    logger.error(f"Monitoring cycle failed: {e}")
                
                await asyncio.sleep(interval)
                
        except asyncio.CancelledError:
            logger.info("Continuous monitoring stopped")
        except Exception as e:
            logger.error(f"Monitoring failed: {e}")
            raise


# Пример использования
async def main():
    """Пример использования интроспектора."""
    introspector = SystemIntrospector()
    
    # Однократная интроспекция
    result = await introspector.introspect()
    print(await introspector.generate_report('text'))
    
    # Запуск непрерывного мониторинга
    # monitoring_task = asyncio.create_task(
    #     introspector.continuous_monitoring(interval=30)
    # )
    
    # await asyncio.sleep(300)  # Мониторинг 5 минут
    # monitoring_task.cancel()


if __name__ == "__main__":
    asyncio.run(main())