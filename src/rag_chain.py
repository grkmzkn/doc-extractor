"""
ADIM 4: RAG CHAIN (SORU-CEVAP) MODÜLÜ
=====================================
Bu modül kullanıcının sorusunu alır ve PDF içeriğine göre cevap üretir.

RAG (Retrieval-Augmented Generation) Akışı:
1. Kullanıcı sorusu gelir
2. Vector store'dan ilgili parçalar bulunur (Retrieval)
3. Bulunan parçalar + soru LLM'e gönderilir (Augmentation)
4. LLM cevap üretir (Generation)

Neden RAG?
- LLM'ler eğitim verisinde olmayan bilgileri bilmez
- Halüsinasyon (uydurma) riskini azaltır
- Güncel ve spesifik bilgiye erişim sağlar
- Kaynak göstererek güvenilirlik artırır

Google Gemini 2.0 Flash:
- Ücretsiz tier: 15 istek/dakika, 1500 istek/gün
- Hızlı ve güçlü model
- Türkçe desteği mükemmel

Prompt Engineering:
- System prompt: LLM'e rolünü ve kuralları söyler
- Context: Bulunan ilgili parçalar
- Question: Kullanıcının sorusu
"""

import google.generativeai as genai
from langchain_core.documents import Document
from typing import List, Dict
import os
from dotenv import load_dotenv

load_dotenv()


class RAGChain:
    """Soru-Cevap zinciri - Google Gemini tabanlı."""
    
    def __init__(self, vector_store, model_name: str = "gemini-2.0-flash"):
        """
        RAG zincirini başlat.
        
        Args:
            vector_store: VectorStore instance
            model_name: Kullanılacak Gemini modeli
                - gemini-2.0-flash: Hızlı ve ücretsiz (önerilen)
                - gemini-1.5-pro: Daha güçlü ama sınırlı
        """
        self.vector_store = vector_store
        self.model_name = model_name
        
        # API Key kontrolü
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY bulunamadı!\n"
                ".env dosyasına GOOGLE_API_KEY=your-api-key ekleyin.\n"
                "API key almak için: https://aistudio.google.com/apikey"
            )
        
        # Gemini'yi yapılandır
        genai.configure(api_key=api_key)
        
        # Model oluştur
        self.model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=genai.GenerationConfig(
                temperature=0.3,
                max_output_tokens=8192,  # Artırıldı (1024 -> 8192)
            )
        )
        
        # System prompt
        self.system_prompt = """Sen bir kullanım kılavuzu asistanısın.
Sana verilen bağlam bilgilerini kullanarak kullanıcının sorularını yanıtla.

KURALLAR:
1. SADECE verilen bağlamdaki bilgileri kullan
2. Eğer cevap bağlamda yoksa, "Bu bilgi mevcut belgede bulunmuyor" de
3. Cevaplarını net ve anlaşılır tut
4. Mümkünse hangi sayfadan bilgi aldığını belirt
5. Türkçe yanıt ver"""
        
        print(f"🤖 RAG Chain başlatıldı")
        print(f"   Model: Google {model_name}")
    
    def _format_context(self, documents: List[Document]) -> str:
        """Dökümanları context string'ine çevir."""
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            page = doc.metadata.get("page", "?")
            context_parts.append(
                f"[Kaynak {i} - Sayfa {page}]\n{doc.page_content}"
            )
        
        return "\n\n---\n\n".join(context_parts)
    
    def _generate_response(self, context: str, question: str) -> str:
        """Gemini ile cevap üret."""
        prompt = f"""{self.system_prompt}

BAĞLAM:
{context}

SORU: {question}

CEVAP:"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Hata oluştu: {str(e)}"
    
    def ask(self, question: str, k: int = 4, show_sources: bool = True) -> Dict:
        """
        Soru sor ve cevap al.
        
        Args:
            question: Kullanıcının sorusu
            k: Kullanılacak kaynak sayısı
            show_sources: Kaynakları göster mi?
            
        Returns:
            {answer, sources} dictionary
        """
        print(f"\n❓ Soru: {question}")
        
        # 1. İlgili dökümanları bul
        relevant_docs = self.vector_store.similarity_search(question, k=k)
        
        if not relevant_docs:
            return {
                "answer": "Bu konuyla ilgili bilgi bulunamadı.",
                "sources": []
            }
        
        # 2. Context'i hazırla
        context = self._format_context(relevant_docs)
        
        print("💭 Gemini cevap oluşturuyor...")
        
        # 3. LLM'den cevap al
        answer = self._generate_response(context, question)
        
        # 4. Sonuçları hazırla
        sources = []
        for doc in relevant_docs:
            sources.append({
                "page": doc.metadata.get("page"),
                "content_preview": doc.page_content[:100] + "..."
            })
        
        result = {
            "answer": answer,
            "sources": sources
        }
        
        # Cevabı göster
        print("\n" + "=" * 60)
        print("💡 CEVAP:")
        print("=" * 60)
        print(result["answer"])
        
        if show_sources and sources:
            print("\n📚 KAYNAKLAR:")
            for i, src in enumerate(sources, 1):
                print(f"   {i}. Sayfa {src['page']}")
        
        return result


# Test için
if __name__ == "__main__":
    print("RAG Chain modülü - Google Gemini tabanlı")
    print("Test için main.py'ı çalıştırın")
