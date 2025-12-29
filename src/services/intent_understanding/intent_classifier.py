"""
Классификатор намерений с поддержкой самосовершенствования.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import logging
import asyncio

import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline
)

from ...core.meta_cognition.knowledge_gap_detector import KnowledgeGapDetector

logger = logging.getLogger(__name__)


class IntentType(str, Enum):
    """Типы намерений."""
    QUERY = "query"
    COMMAND = "command"
    CONVERSATION = "conversation"
    LEARNING = "learning"
    OPTIMIZATION = "optimization"
    DIAGNOSTIC = "diagnostic"
    CREATIVE = "creative"
    UNKNOWN = "unknown"


class IntentConfidence(str, Enum):
    """Уровни уверенности в классификации."""
    HIGH = "high"      # > 0.8
    MEDIUM = "medium"  # 0.5 - 0.8
    LOW = "low"        # < 0.5


@dataclass
class IntentResult:
    """Результат классификации намерения."""
    text: str
    intent_type: IntentType
    confidence: float
    confidence_level: IntentConfidence
    entities: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    alternatives: List[Tuple[IntentType, float]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class IntentClassifier(BaseModel):
    """Классификатор намерений с самосовершенствованием."""
    
    # Модели
    transformer_model: Optional[Any] = None
    tokenizer: Optional[Any] = None
    embedding_model: Optional[SentenceTransformer] = None
    classifier_pipeline: Optional[Any] = None
    
    # Конфигурация
    model_name: str = "bert-base-uncased"
    embedding_model_name: str = "all-MiniLM-L6-v2"
    confidence_thresholds: Dict[IntentConfidence, float] = Field(
        default={
            IntentConfidence.HIGH: 0.8,
            IntentConfidence.MEDIUM: 0.5,
            IntentConfidence.LOW: 0.0
        }
    )
    
    # Кэширование
    intent_cache: Dict[str, IntentResult] = Field(default_factory=dict)
    embedding_cache: Dict[str, np.ndarray] = Field(default_factory=dict)
    
    # Компоненты для самосовершенствования
    knowledge_gap_detector: KnowledgeGapDetector = Field(
        default_factory=KnowledgeGapDetector
    )
    
    # Статистика
    classification_stats: Dict[str, int] = Field(default_factory=dict)
    confusion_patterns: List[Dict] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    async def initialize(self):
        """Инициализация моделей."""
        logger.info(f"Initializing IntentClassifier with model: {self.model_name}")
        
        try:
            # Загрузка моделей
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.transformer_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=len(IntentType)
            )
            
            # Создание pipeline для классификации
            self.classifier_pipeline = pipeline(
                "text-classification",
                model=self.transformer_model,
                tokenizer=self.tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
            
            # Загрузка модели для эмбеддингов
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            
            logger.info("IntentClassifier initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize IntentClassifier: {e}")
            raise
    
    def _get_confidence_level(self, confidence: float) -> IntentConfidence:
        """Определение уровня уверенности."""
        if confidence >= self.confidence_thresholds[IntentConfidence.HIGH]:
            return IntentConfidence.HIGH
        elif confidence >= self.confidence_thresholds[IntentConfidence.MEDIUM]:
            return IntentConfidence.MEDIUM
        else:
            return IntentConfidence.LOW
    
    async def extract_entities(self, text: str) -> Dict[str, Any]:
        """Извлечение сущностей из текста."""
        entities = {}
        
        # Извлечение числовых значений
        numbers = re.findall(r'\b\d+\b', text)
        if numbers:
            entities['numbers'] = [int(n) for n in numbers]
        
        # Извлечение специальных команд
        command_patterns = {
            'optimize': r'\b(optimize|improve|speed up|make faster)\b',
            'learn': r'\b(learn|teach|study|understand)\b',
            'create': r'\b(create|make|build|generate)\b',
            'analyze': r'\b(analyze|examine|investigate|study)\b',
            'help': r'\b(help|assist|support|guide)\b'
        }
        
        for entity_type, pattern in command_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities[entity_type] = matches
        
        # Извлечение контекстных фраз
        context_phrases = [
            'how to', 'what is', 'why does', 'can you',
            'please', 'I need', 'I want', 'show me'
        ]
        
        found_phrases = []
        for phrase in context_phrases:
            if phrase in text.lower():
                found_phrases.append(phrase)
        
        if found_phrases:
            entities['context_phrases'] = found_phrases
        
        return entities
    
    async def get_text_embedding(self, text: str) -> np.ndarray:
        """Получение эмбеддинга текста."""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        try:
            embedding = self.embedding_model.encode(text)
            self.embedding_cache[text] = embedding
            
            # Ограничение размера кэша
            if len(self.embedding_cache) > 1000:
                # Удаляем старые записи
                oldest_key = next(iter(self.embedding_cache))
                del self.embedding_cache[oldest_key]
            
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to get embedding for text: {e}")
            return np.zeros(384)  # Размерность по умолчанию
    
    async def classify_with_transformer(self, text: str) -> Tuple[IntentType, float]:
        """Классификация с использованием трансформеров."""
        try:
            if not self.classifier_pipeline:
                await self.initialize()
            
            # Классификация
            result = self.classifier_pipeline(text)[0]
            
            # Маппинг меток к IntentType
            label_map = {
                'LABEL_0': IntentType.QUERY,
                'LABEL_1': IntentType.COMMAND,
                'LABEL_2': IntentType.CONVERSATION,
                'LABEL_3': IntentType.LEARNING,
                'LABEL_4': IntentType.OPTIMIZATION,
                'LABEL_5': IntentType.DIAGNOSTIC,
                'LABEL_6': IntentType.CREATIVE,
                'LABEL_7': IntentType.UNKNOWN
            }
            
            intent_type = label_map.get(result['label'], IntentType.UNKNOWN)
            confidence = result['score']
            
            return intent_type, confidence
            
        except Exception as e:
            logger.error(f"Transformer classification failed: {e}")
            return IntentType.UNKNOWN, 0.0
    
    async def classify_with_patterns(self, text: str) -> Tuple[IntentType, float]:
        """Классификация на основе паттернов."""
        text_lower = text.lower()
        
        # Паттерны для разных типов намерений
        patterns = {
            IntentType.QUERY: [
                r'what (is|are|was|were)',
                r'how (to|does|do|can)',
                r'why (is|are|does|do)',
                r'when (is|are|does|do|will)',
                r'where (is|are|does|do|can)',
                r'who (is|are|does|do|can)',
                r'which (is|are|does|do|can)',
                r'explain',
                r'describe',
                r'tell me about'
            ],
            IntentType.COMMAND: [
                r'do (this|that|it)',
                r'run',
                r'execute',
                r'start',
                r'stop',
                r'calculate',
                r'compute',
                r'show me',
                r'display',
                r'generate'
            ],
            IntentType.LEARNING: [
                r'learn (about|how)',
                r'teach me',
                r'study',
                r'understand',
                r'explore',
                r'research',
                r'educate',
                r'train',
                r'practice'
            ],
            IntentType.OPTIMIZATION: [
                r'optimize',
                r'improve',
                r'enhance',
                r'make faster',
                r'speed up',
                r'refactor',
                r'clean up',
                r'fix',
                r'repair'
            ],
            IntentType.DIAGNOSTIC: [
                r'what\'s wrong',
                r'why (error|fail|crash)',
                r'debug',
                r'diagnose',
                r'check',
                r'verify',
                r'test',
                r'validate',
                r'inspect'
            ]
        }
        
        # Проверка паттернов
        matches = {}
        for intent_type, intent_patterns in patterns.items():
            for pattern in intent_patterns:
                if re.search(pattern, text_lower):
                    if intent_type not in matches:
                        matches[intent_type] = 0
                    matches[intent_type] += 1
        
        if matches:
            # Выбор намерения с наибольшим количеством совпадений
            best_intent = max(matches.items(), key=lambda x: x[1])
            intent_type = best_intent[0]
            
            # Расчет уверенности на основе количества совпадений
            total_matches = sum(matches.values())
            confidence = best_intent[1] / total_matches
            
            return intent_type, min(confidence, 0.9)  # Ограничиваем уверенность
        
        return IntentType.CONVERSATION, 0.6
    
    async def get_similar_intents(self, 
                                text: str, 
                                k: int = 3) -> List[Tuple[IntentType, float]]:
        """Поиск похожих намерений в истории."""
        if not self.intent_cache:
            return []
        
        try:
            # Получение эмбеддинга текущего текста
            current_embedding = await self.get_text_embedding(text)
            
            # Расчет схожести с историей
            similarities = []
            for cached_text, cached_result in self.intent_cache.items():
                cached_embedding = await self.get_text_embedding(cached_text)
                
                # Косинусная схожесть
                similarity = np.dot(
                    current_embedding, 
                    cached_embedding
                ) / (
                    np.linalg.norm(current_embedding) * 
                    np.linalg.norm(cached_embedding)
                )
                
                similarities.append((
                    cached_result.intent_type,
                    float(similarity),
                    cached_text
                ))
            
            # Сортировка по убыванию схожести
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Возврат топ-k результатов
            return [(intent, score) for intent, score, _ in similarities[:k]]
            
        except Exception as e:
            logger.error(f"Failed to find similar intents: {e}")
            return []
    
    async def detect_intent_confusion(self, 
                                    text: str, 
                                    results: List[Tuple[IntentType, float]]) -> bool:
        """Обнаружение неоднозначности в классификации."""
        if len(results) < 2:
            return False
        
        # Разница между лучшим и вторым результатом
        best_score = results[0][1]
        second_best_score = results[1][1]
        
        # Если разница небольшая - возможна путаница
        confusion_threshold = 0.2
        if best_score - second_best_score < confusion_threshold:
            return True
        
        # Проверка на низкую общую уверенность
        if best_score < 0.5:
            return True
        
        return False
    
    async def classify(self, text: str, context: Optional[Dict] = None) -> IntentResult:
        """Основной метод классификации намерений."""
        start_time = datetime.now()
        
        # Проверка кэша
        if text in self.intent_cache:
            logger.debug(f"Intent cache hit for: {text[:50]}...")
            cached_result = self.intent_cache[text]
            cached_result.timestamp = datetime.now()
            return cached_result
        
        try:
            # Извлечение сущностей
            entities = await self.extract_entities(text)
            
            # Мультимодальная классификация
            transformer_intent, transformer_confidence = await self.classify_with_transformer(text)
            pattern_intent, pattern_confidence = await self.classify_with_patterns(text)
            
            # Поиск похожих намерений
            similar_intents = await self.get_similar_intents(text)
            
            # Взвешенное объединение результатов
            final_intent = transformer_intent
            final_confidence = transformer_confidence
            
            # Учет результатов pattern matching
            if pattern_confidence > 0.7 and pattern_intent != IntentType.CONVERSATION:
                # Если pattern matching уверен, используем его результат
                weight = 0.7
                final_confidence = (
                    weight * pattern_confidence + 
                    (1 - weight) * transformer_confidence
                )
                final_intent = pattern_intent
            
            # Учет похожих намерений
            if similar_intents:
                similar_intent, similarity_score = similar_intents[0]
                if similarity_score > 0.8:
                    # Если есть очень похожее намерение, учитываем его
                    weight = 0.3
                    final_confidence = (
                        weight * similarity_score + 
                        (1 - weight) * final_confidence
                    )
            
            # Определение уровня уверенности
            confidence_level = self._get_confidence_level(final_confidence)
            
            # Поиск альтернативных вариантов
            alternatives = []
            if transformer_intent != final_intent:
                alternatives.append((transformer_intent, transformer_confidence))
            
            for intent, score in similar_intents[:3]:
                if intent != final_intent:
                    alternatives.append((intent, score))
            
            # Уникализация альтернатив
            unique_alternatives = []
            seen_intents = set()
            for intent, score in alternatives:
                if intent not in seen_intents:
                    seen_intents.add(intent)
                    unique_alternatives.append((intent, score))
            
            # Обнаружение путаницы
            confusion_detected = await self.detect_intent_confusion(
                text, 
                [(final_intent, final_confidence)] + unique_alternatives
            )
            
            # Создание результата
            result = IntentResult(
                text=text,
                intent_type=final_intent,
                confidence=final_confidence,
                confidence_level=confidence_level,
                entities=entities,
                context=context or {},
                alternatives=unique_alternatives,
                metadata={
                    'transformer_intent': transformer_intent,
                    'transformer_confidence': transformer_confidence,
                    'pattern_intent': pattern_intent,
                    'pattern_confidence': pattern_confidence,
                    'similar_intents_found': len(similar_intents),
                    'confusion_detected': confusion_detected,
                    'processing_time_ms': (
                        datetime.now() - start_time
                    ).total_seconds() * 1000
                }
            )
            
            # Кэширование результата
            self.intent_cache[text] = result
            
            # Обновление статистики
            self._update_statistics(final_intent, final_confidence)
            
            # Обнаружение пробелов в знаниях
            if final_confidence < 0.5 or confusion_detected:
                await self._detect_knowledge_gap(text, result)
            
            logger.info(
                f"Classified: '{text[:50]}...' as {final_intent} "
                f"(confidence: {final_confidence:.2f}, level: {confidence_level})"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Intent classification failed for text: '{text[:50]}...': {e}")
            
            # Возврат результата по умолчанию
            return IntentResult(
                text=text,
                intent_type=IntentType.UNKNOWN,
                confidence=0.0,
                confidence_level=IntentConfidence.LOW,
                metadata={'error': str(e)}
            )
    
    def _update_statistics(self, intent_type: IntentType, confidence: float):
        """Обновление статистики классификации."""
        # Обновление счетчиков
        intent_key = str(intent_type)
        if intent_key not in self.classification_stats:
            self.classification_stats[intent_key] = 0
        self.classification_stats[intent_key] += 1
        
        # Запись паттернов с низкой уверенностью
        if confidence < 0.5:
            self.confusion_patterns.append({
                'intent_type': intent_type,
                'confidence': confidence,
                'timestamp': datetime.now()
            })
            
            # Ограничение размера списка
            if len(self.confusion_patterns) > 100:
                self.confusion_patterns = self.confusion_patterns[-100:]
    
    async def _detect_knowledge_gap(self, text: str, result: IntentResult):
        """Обнаружение пробелов в знаниях."""
        try:
            gap_info = {
                'text': text,
                'classified_intent': result.intent_type,
                'confidence': result.confidence,
                'alternatives': result.alternatives,
                'entities': result.entities
            }
            
            await self.knowledge_gap_detector.detect_gap(
                domain="intent_classification",
                data=gap_info,
                confidence=result.confidence
            )
            
        except Exception as e:
            logger.error(f"Failed to detect knowledge gap: {e}")
    
    async def batch_classify(self, 
                           texts: List[str], 
                           contexts: Optional[List[Dict]] = None) -> List[IntentResult]:
        """Пакетная классификация намерений."""
        results = []
        
        # Параллельная обработка
        tasks = []
        for i, text in enumerate(texts):
            context = contexts[i] if contexts and i < len(contexts) else None
            task = asyncio.create_task(self.classify(text, context))
            tasks.append(task)
        
        # Ожидание результатов
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Обработка результатов
        valid_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Batch classification failed for text {i}: {result}")
                # Создание результата по умолчанию
                default_result = IntentResult(
                    text=texts[i],
                    intent_type=IntentType.UNKNOWN,
                    confidence=0.0,
                    confidence_level=IntentConfidence.LOW,
                    metadata={'error': str(result)}
                )
                valid_results.append(default_result)
            else:
                valid_results.append(result)
        
        return valid_results
    
    async def analyze_clusters(self, texts: List[str]) -> Dict[str, Any]:
        """Анализ кластеров текстов для обнаружения новых типов намерений."""
        try:
            # Получение эмбеддингов
            embeddings = []
            valid_texts = []
            
            for text in texts:
                embedding = await self.get_text_embedding(text)
                embeddings.append(embedding)
                valid_texts.append(text)
            
            if not embeddings:
                return {'clusters': [], 'new_intents': []}
            
            # Кластеризация
            embeddings_array = np.array(embeddings)
            clustering = DBSCAN(eps=0.5, min_samples=2).fit(embeddings_array)
            
            # Анализ кластеров
            clusters = {}
            for i, label in enumerate(clustering.labels_):
                if label not in clusters:
                    clusters[label] = []
                clusters[label].append({
                    'text': valid_texts[i],
                    'embedding': embeddings[i].tolist()
                })
            
            # Поиск потенциально новых типов намерений
            new_intents = []
            for cluster_id, cluster_data in clusters.items():
                if cluster_id != -1 and len(cluster_data) >= 3:  # Игнорируем шум
                    # Анализ общего содержания кластера
                    cluster_texts = [item['text'] for item in cluster_data]
                    
                    # Попытка классифицировать
                    intent_counts = {}
                    for text in cluster_texts:
                        result = await self.classify(text)
                        intent_key = str(result.intent_type)
                        if intent_key not in intent_counts:
                            intent_counts[intent_key] = 0
                        intent_counts[intent_key] += 1
                    
                    # Если кластер не соответствует существующим типам
                    if len(intent_counts) > 1 or list(intent_counts.values())[0] < len(cluster_texts) * 0.7:
                        new_intents.append({
                            'cluster_id': cluster_id,
                            'size': len(cluster_data),
                            'sample_texts': cluster_texts[:3],
                            'intent_distribution': intent_counts
                        })
            
            return {
                'total_clusters': len(clusters),
                'noise_points': len([x for x in clustering.labels_ if x == -1]),
                'clusters': clusters,
                'new_intents': new_intents
            }
            
        except Exception as e:
            logger.error(f"Cluster analysis failed: {e}")
            return {'error': str(e)}
    
    def get_statistics(self) -> Dict[str, Any]:
        """Получение статистики работы классификатора."""
        total_classifications = sum(self.classification_stats.values())
        
        # Расчет распределения
        distribution = {}
        for intent, count in self.classification_stats.items():
            if total_classifications > 0:
                percentage = (count / total_classifications) * 100
            else:
                percentage = 0
            distribution[intent] = {
                'count': count,
                'percentage': percentage
            }
        
        # Анализ уверенности
        low_confidence_count = len([
            p for p in self.confusion_patterns 
            if p['confidence'] < 0.5
        ])
        
        return {
            'total_classifications': total_classifications,
            'intent_distribution': distribution,
            'cache_size': len(self.intent_cache),
            'embedding_cache_size': len(self.embedding_cache),
            'low_confidence_patterns': low_confidence_count,
            'total_confusion_patterns': len(self.confusion_patterns)
        }
    
    async def retrain_on_new_data(self, 
                                training_data: List[Dict[str, Any]]):
        """Дообучение на новых данных."""
        logger.info(f"Starting retraining with {len(training_data)} samples")
        
        try:
            # Подготовка данных
            texts = [item['text'] for item in training_data]
            labels = [item['label'] for item in training_data]
            
            # Здесь будет логика дообучения модели
            # Это упрощенный пример
            
            logger.info("Retraining completed (simulated)")
            
            # Очистка кэша после переобучения
            self.intent_cache.clear()
            self.embedding_cache.clear()
            
        except Exception as e:
            logger.error(f"Retraining failed: {e}")
            raise
    
    async def self_improve(self):
        """Автоматическое улучшение классификатора."""
        logger.info("Starting self-improvement cycle")
        
        try:
            # Анализ паттернов с низкой уверенностью
            low_confidence_patterns = [
                p for p in self.confusion_patterns 
                if p['confidence'] < 0.5
            ]
            
            if low_confidence_patterns:
                logger.info(
                    f"Found {len(low_confidence_patterns)} low-confidence patterns"
                )
                
                # Создание тренировочных данных из проблемных паттернов
                training_data = []
                for pattern in low_confidence_patterns:
                    # Здесь нужно создать реальные тренировочные данные
                    # Это упрощенный пример
                    training_data.append({
                        'text': f"Sample text for {pattern['intent_type']}",
                        'label': str(pattern['intent_type'])
                    })
                
                # Дообучение
                if training_data:
                    await self.retrain_on_new_data(training_data)
            
            # Анализ кластеров для новых типов намерений
            if len(self.intent_cache) >= 50:
                cached_texts = list(self.intent_cache.keys())[:100]
                cluster_analysis = await self.analyze_clusters(cached_texts)
                
                if cluster_analysis.get('new_intents'):
                    logger.info(
                        f"Found {len(cluster_analysis['new_intents'])} "
                        f"potential new intent types"
                    )
            
            logger.info("Self-improvement cycle completed")
            
        except Exception as e:
            logger.error(f"Self-improvement failed: {e}")


# Пример использования
async def example_classification():
    """Пример использования классификатора намерений."""
    
    # Создание классификатора
    classifier = IntentClassifier()
    await classifier.initialize()
    
    # Тестовые фразы
    test_phrases = [
        "How can I optimize my Python code?",
        "What is machine learning?",
        "Please run the diagnostic tests",
        "Teach me about neural networks",
        "I want to create a web application",
        "Why is this function so slow?",
        "Can you help me debug this issue?",
        "Let's talk about artificial intelligence",
        "Show me how to use this system",
        "What's the weather like today?"
    ]
    
    # Классификация
    print("Intent Classification Examples:")
    print("=" * 60)
    
    for phrase in test_phrases:
        result = await classifier.classify(phrase)
        
        print(f"\nText: {phrase}")
        print(f"Intent: {result.intent_type}")
        print(f"Confidence: {result.confidence:.2f} ({result.confidence_level})")
        
        if result.alternatives:
            print("Alternatives:")
            for alt_intent, alt_confidence in result.alternatives[:2]:
                print(f"  - {alt_intent}: {alt_confidence:.2f}")
        
        if result.entities:
            print(f"Entities: {result.entities}")
    
    # Статистика
    print("\n" + "=" * 60)
    stats = classifier.get_statistics()
    print(f"\nClassifier Statistics:")
    print(f"Total classifications: {stats['total_classifications']}")
    print(f"Cache size: {stats['cache_size']}")
    
    # Запуск самосовершенствования
    print("\nStarting self-improvement...")
    await classifier.self_improve()
    
    return classifier


if __name__ == "__main__":
    asyncio.run(example_classification())