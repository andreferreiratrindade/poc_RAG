# ingest.py (Versão Avançada Multipáginas com Filtros)
import os
import requests
from bs4 import BeautifulSoup
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
import chromadb

HOST_OLLAMA_URL = "http://host.docker.internal:11434"

Settings.embed_model = OllamaEmbedding(model_name="mxbai-embed-large", base_url=HOST_OLLAMA_URL, embed_batch_size=5)
Settings.node_parser = SentenceSplitter(chunk_size=300, chunk_overlap=30)

def limpar_html_confluence(soup_obj):
    """
    Remove tags de script, estilo e menus do Confluence antes do processamento.
    """
    for ruido in soup_obj.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside']):
        ruido.decompose()
    for classe_ruido in ['ia-sidebar', 'wiki-sidebar', 'splitter-sidebar', 'aui-header', 'footer-container', 'noprint']:
        for el in soup_obj.find_all(class_=classe_ruido):
            el.decompose()
    return soup_obj

def rastrear_e_extrair_espaco():
    url_base = "https://openfinancebrasil.atlassian.net"
    url_inicial = f"{url_base}/wiki/spaces/OF/overview?homepageId=17367041"

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    paginas_para_visitar = [url_inicial]
    paginas_visitadas = set()
    documentos_finais = []

    print("🛰️ Iniciando mapeamento do espaço público 'OF'...")

    MAX_PAGINAS = 500

    while paginas_para_visitar and len(paginas_visitadas) < MAX_PAGINAS:
        url_atual = paginas_para_visitar.pop(0)
        if url_atual in paginas_visitadas:
            continue

        try:
            resposta = requests.get(url_atual, headers=headers, timeout=10)
            if resposta.status_code != 200:
                continue
        except Exception:
            continue

        paginas_visitadas.add(url_atual)
        soup = BeautifulSoup(resposta.text, 'html.parser')

        # Limpa o HTML para remover menus globais e scripts
        # soup = limpar_html_confluence(soup)

        # 1. Extração do conteúdo textual da página atual
        conteudo = soup.find(id="main-content") or soup.find(class_="wiki-content")
        if conteudo:
            titulo = soup.find("title").text.strip() if soup.find("title") else url_atual

            # --- LÓGICA DE FILTRO / PULAR PÁGINAS ---
            # Verifica se o título começa com os termos indesejados
            if titulo.startswith("Histórico de Especificações") or titulo.startswith("Changelog"):
                print(f"⏭️ [Ignorado] Página pulada pelo filtro de título: {titulo}")
                continue

            texto_limpo = conteudo.get_text(separator="\n", strip=True)

            # Evita páginas que eventualmente fiquem vazias
            if not texto_limpo.strip():
                continue

            doc = Document(
                text=texto_limpo,
                metadata={"title": titulo, "url": url_atual, "space": "OF"}
            )
            documentos_finais.append(doc)
            print(f"📥 [{len(documentos_finais)}] Coletado: {titulo}")

        # 2. Descobrindo novas páginas internas do mesmo espaço para expandir a busca
        for link in soup.find_all("a", href=True):
            href = link["href"]
            if href.startswith("/wiki/spaces/OF/") and url_base + href not in paginas_visitadas:
                paginas_para_visitar.append(url_base + href)

    return documentos_finais

def executar_pipeline():
    documentos = rastrear_e_extrair_espaco()
    if not documentos:
        print("❌ Falha crítica: Nenhuma página encontrada.")
        return

    db = chromadb.PersistentClient(path="./chroma_db_local")
    colecao = db.get_or_create_collection("open_finance_brasil_local")

    vector_store = ChromaVectorStore(chroma_collection=colecao)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print(f"\n🧠 Vetorizando {len(documentos)} páginas mapeadas no ChromaDB...")
    VectorStoreIndex.from_documents(documentos, storage_context=storage_context, show_progress=True)
    print("🎉 Ingestão de escopo completo concluída!")

if __name__ == "__main__":
    executar_pipeline()
