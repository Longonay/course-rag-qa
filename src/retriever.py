"""检索模块：文本切分 + TF-IDF 向量化 + 余弦相似度检索。

这是可离线运行的基线实现，不依赖外部 API。
升级路径：把 TF-IDF 换成 embedding 模型（如 bge-small-zh）+ 向量数据库，
接口保持不变。生成环节可接大模型 API，把检索片段作为上下文生成答案；
无 API 时使用抽取式回答（直接返回最相关片段并标注出处）。
"""
import math, re
from collections import Counter


def chunk_text(text, max_len=220, overlap=40):
    """按段落切分，过长段落再按长度切，块间保留重叠避免语义截断。"""
    chunks = []
    for para in re.split(r"\n+", text):
        para = para.strip().lstrip("#").strip()
        if len(para) < 8:
            continue
        start = 0
        while start < len(para):
            chunks.append(para[start:start + max_len])
            if start + max_len >= len(para):
                break
            start += max_len - overlap
    return chunks


def tokenize(text):
    """中文按字 bigram 切分，英文按单词，兼顾召回与区分度。"""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    chars = re.findall(r"[一-鿿]", text)
    tokens += ["".join(chars[i:i + 2]) for i in range(len(chars) - 1)]
    tokens += chars
    return tokens


class TfidfRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.docs = [Counter(tokenize(c)) for c in chunks]
        df = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        n = len(chunks)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vectors = [self._vectorize(doc) for doc in self.docs]

    def _vectorize(self, counter):
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0)
               for t, c in counter.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query, top_k=3):
        qvec = self._vectorize(Counter(tokenize(query)))
        scored = []
        for i, vec in enumerate(self.vectors):
            score = sum(qvec.get(t, 0) * v for t, v in vec.items())
            scored.append((score, i))
        scored.sort(reverse=True)
        return [{"chunk": self.chunks[i], "score": round(s, 4)}
                for s, i in scored[:top_k] if s > 0]
