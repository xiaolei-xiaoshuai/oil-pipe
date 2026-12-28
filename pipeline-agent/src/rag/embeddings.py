"""
向量化模块
支持Dense和Sparse Embedding
"""

from typing import List, Optional, Tuple
import numpy as np
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings

from src.config import settings
from src.utils import logger


class _LocalSentenceEmbeddings(Embeddings):
    """本地 sentence-transformers Embedding（无网络、无 API key，CPU 可跑）。"""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")
        logger.info(
            "Local embedding model loaded: {} (dim={})",
            model_name, self._model.get_sentence_embedding_dimension(),
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self._model.encode(
            [t or "" for t in texts], batch_size=32, show_progress_bar=False, normalize_embeddings=True
        )
        return [list(v) for v in vectors]

    def embed_query(self, text: str) -> List[float]:
        return list(self._model.encode(text or "", normalize_embeddings=True))


def _new_local_dense():
    """创建本地 Dense Embedding（懒加载；模型缺失时抛错由调用方降级）。"""
    return _LocalSentenceEmbeddings(settings.EMBEDDING_LOCAL_MODEL)


class HybridEmbeddings:
    """
    混合Embedding

    支持：
    1. Dense Embedding - 远端API（OpenAI/通义千问）或本地sentence-transformers小模型
    2. Sparse Embedding - 使用BM25
    """

    def __init__(
        self,
        model: str = None,
        dimension: int = None,
        use_sparse: bool = True
    ):
        """
        初始化混合Embedding

        Args:
            model: Embedding模型名称
            dimension: 向量维度
            use_sparse: 是否启用稀疏向量（BM25）
        """
        self.backend = settings.EMBEDDING_BACKEND  # "api" | "local"
        if self.backend == "local":
            # 本地小模型：模型名跟随本地模型；维度以模型真实输出为准（首次读取
            # .dimension 时从模型推断，如 bge-small-zh-v1.5=512），显式传入 dimension
            # 时以其为准，不受 api 用的 EMBEDDING_DIMENSION(1024) 影响
            self.model = model or settings.EMBEDDING_LOCAL_MODEL
            self._dimension = int(dimension) if dimension else None
        else:
            self.model = model or settings.EMBEDDING_MODEL
            self._dimension = int(dimension or settings.EMBEDDING_DIMENSION)
        self.use_sparse = use_sparse
        self.max_batch_size = 10

        # Dense Embeddings（懒加载；local 走 SBertEmbeddings，api 走 OpenAIEmbeddings）
        self._dense_embeddings = None

        # Sparse Embeddings (BM25)
        self._bm25 = None
        self._corpus = []
        self._tokenized_corpus = []

    @property
    def dimension(self) -> int:
        """向量维度。

        local 后端：未显式指定时从真实模型推断（首次读取触发模型加载），
        不再硬编码 384 —— bge-small-zh-v1.5 实际 512 维，硬编码会让 Milvus
        collection schema 维度与真实向量不符（整批插入失败）。
        api 后端：__init__ 时即取 EMBEDDING_DIMENSION。
        """
        if self._dimension is None:
            self._dimension = self._infer_local_dimension()
        return self._dimension

    @dimension.setter
    def dimension(self, value: int):
        # 保持可外部赋值：eval 索引脚本按既有 collection schema 维度覆写
        self._dimension = int(value)

    def _infer_local_dimension(self) -> int:
        """读取已加载本地模型的真实向量维度；失败回退旧默认 384 并告警。"""
        try:
            de = self.dense_embeddings  # 触发模型加载
            dim = int(de._model.get_sentence_embedding_dimension())
            logger.info(f"本地 embedding 维度推断: {self.model} → {dim}")
            return dim
        except Exception as e:
            logger.warning(f"本地 embedding 维度推断失败，回退默认 384: {e}")
            return 384

    @property
    def dense_embeddings(self):
        """获取Dense Embedding模型（懒加载；按 backend 选择 api / local）"""
        if self._dense_embeddings is None:
            if self.backend == "local":
                self._dense_embeddings = _new_local_dense()
            else:
                self._dense_embeddings = OpenAIEmbeddings(
                    api_key=settings.EMBEDDING_API_KEY,
                    base_url=settings.EMBEDDING_API_BASE,
                    model=self.model,
                    check_embedding_ctx_length=False,
                    chunk_size=self.max_batch_size,
                )
        return self._dense_embeddings

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        对文档列表进行Dense Embedding

        Args:
            texts: 文本列表

        Returns:
            向量列表
        """
        try:
            embeddings: List[List[float]] = []
            for index in range(0, len(texts), self.max_batch_size):
                batch = texts[index:index + self.max_batch_size]
                if not batch:
                    continue
                embeddings.extend(self.dense_embeddings.embed_documents(batch))
            logger.info(f"成功生成 {len(embeddings)} 个文档向量")
            return embeddings
        except Exception as e:
            logger.error(f"文档向量化失败: {e}")
            raise

    def embed_query(self, text: str) -> List[float]:
        """
        对查询进行Dense Embedding

        Args:
            text: 查询文本

        Returns:
            向量
        """
        try:
            embedding = self.dense_embeddings.embed_query(text)
            return embedding
        except Exception as e:
            logger.error(f"查询向量化失败: {e}")
            raise

    def build_sparse_index(self, corpus: List[str]):
        """
        构建BM25稀疏索引

        Args:
            corpus: 文档语料库
        """
        if not self.use_sparse:
            return

        try:
            from rank_bm25 import BM25Okapi

            self._corpus = corpus
            # 简单分词（中文按字，英文按词）
            self._tokenized_corpus = [self._tokenize(doc) for doc in corpus]
            self._bm25 = BM25Okapi(self._tokenized_corpus)
            logger.info(f"BM25索引构建完成，文档数: {len(corpus)}")
        except ImportError:
            logger.warning("rank_bm25未安装，稀疏检索不可用")
            self.use_sparse = False
            self.clear_sparse_index()
        except Exception as e:
            logger.error(f"BM25索引构建失败: {e}")
            self.clear_sparse_index()

    def clear_sparse_index(self):
        """清空BM25稀疏索引状态。"""

        self._bm25 = None
        self._corpus = []
        self._tokenized_corpus = []

    def sparse_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        BM25稀疏检索

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            [(doc_index, score), ...]
        """
        if not self.use_sparse or self._bm25 is None:
            return []

        try:
            tokenized_query = self._tokenize(query)
            scores = self._bm25.get_scores(tokenized_query)

            # 获取top_k结果
            top_indices = np.argsort(scores)[::-1][:top_k]
            results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

            return results
        except Exception as e:
            logger.error(f"BM25检索失败: {e}")
            return []

    def _tokenize(self, text: str) -> List[str]:
        """
        简单分词

        中文按字符，英文按空格和标点
        """
        import re

        tokens = []
        # 按空格和标点分割
        parts = re.split(r'[\s\.,;:!?，。；：！？\(\)\[\]（）【】]', text.lower())

        for part in parts:
            if not part:
                continue
            # 检查是否包含中文
            if re.search(r'[\u4e00-\u9fff]', part):
                # 中文按字符分
                tokens.extend(list(part))
            else:
                # 英文保持完整
                tokens.append(part)

        return tokens


class EmbeddingCache:
    """Embedding缓存"""

    def __init__(self, max_size: int = 10000):
        """
        初始化缓存

        Args:
            max_size: 最大缓存数量
        """
        self.max_size = max_size
        self._cache = {}

    def get(self, text: str) -> Optional[List[float]]:
        """获取缓存的embedding"""
        import hashlib
        key = hashlib.md5(text.encode()).hexdigest()
        return self._cache.get(key)

    def set(self, text: str, embedding: List[float]):
        """设置embedding缓存"""
        import hashlib

        if len(self._cache) >= self.max_size:
            # 简单LRU：删除第一个
            first_key = next(iter(self._cache))
            del self._cache[first_key]

        key = hashlib.md5(text.encode()).hexdigest()
        self._cache[key] = embedding

    def clear(self):
        """清空缓存"""
        self._cache.clear()


# 全局实例
_embeddings: Optional[HybridEmbeddings] = None
_cache: Optional[EmbeddingCache] = None


def get_embeddings() -> HybridEmbeddings:
    """获取Embedding实例"""
    global _embeddings
    if _embeddings is None:
        _embeddings = HybridEmbeddings()
    return _embeddings


def get_cache() -> EmbeddingCache:
    """获取缓存实例"""
    global _cache
    if _cache is None:
        _cache = EmbeddingCache()
    return _cache
