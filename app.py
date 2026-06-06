"""Document RAG chatbot with Gradio, FAISS, SentenceTransformers, and Gemini.

Before running, create a .env file in this folder with:
GEMINI_API_KEY=your_actual_api_key_here
"""

import os
from dotenv import load_dotenv
import gradio as gr
import fitz
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import google.generativeai as genai
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json
from datetime import datetime
from llama_index.core import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter
load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    raise ValueError('Missing GEMINI_API_KEY. Add it to your .env file.')
genai.configure(api_key=api_key)
gemini_model = genai.GenerativeModel('models/gemini-2.5-flash')
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
llama_embed_model = HuggingFaceEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2')
print('Imports and configuration complete.')

@dataclass
class PageInfo:
    page_num: int
    text: str
    doc_type: Optional[str] = None
    page_in_doc: int = 0

@dataclass
class LogicalDocument:
    doc_id: str
    doc_type: str
    page_start: int
    page_end: int
    text: str
    chunks: List[Dict] = None

@dataclass
class ChunkMetadata:
    chunk_id: str
    doc_id: str
    doc_type: str
    chunk_index: int
    page_start: int
    page_end: int
    text: str
    embedding: Optional[np.ndarray] = None
VALID_DOC_TYPES = ['Cover Letter', 'Certificate Of Quality', 'Packaging Specification', 'Bse/Tse Declaration', 'Material Description', 'Supplier Qualification', 'Chain Of Custody', 'Other']

def clean_doc_type(response):
    cleaned = response.strip().replace('"', '').replace('`', '').replace('*', '').lower().replace('.', '').strip()
    cleaned_title = cleaned.title()
    for label in VALID_DOC_TYPES:
        if label.lower() in cleaned.lower():
            return label
    return cleaned_title

def classify_document_type(text: str, max_length: int=1500) -> str:
    text_sample = text[:max_length] if len(text) > max_length else text
    prompt = f'You are a pharmaceutical document classifier. Based on the page\ncontent below, classify it into ONE of these document types:\n\n- Cover Letter: A formal letter (often starting with "To Whom It\n  May Concern") discussing product information or storage conditions.\n- Certificate of Quality: Contains lot numbers, manufacture dates,\n  expiration dates, and test results (autoclave, gamma irradiation).\n- Packaging Specification: Describes packaging components, materials,\n  part numbers, and configuration change history.\n- BSE/TSE Declaration: A declaration about animal-origin materials\n  and transmissible spongiform encephalopathy compliance.\n- Material Description: Lists materials of construction, sterilization\n  compatibility, and physical properties of a product.\n- Supplier Qualification: Contains supplier audit history,\n  certifications (ISO 9001, ISO 13485), and approved product lists.\n- Chain of Custody: Lists manufactured assemblies, traceability\n  information, and the manufacturing-to-shipment flow.\n- Other: Use ONLY if the content does not match any of the above.\n\nPage content:\n{text_sample}\n\nRespond with ONLY the document type name. No explanation.'
    try:
        response = gemini_model.generate_content(prompt)
        return clean_doc_type(response.text)
    except Exception as e:
        print(f'Classification error: {e}')
        return 'Other'

def detect_document_boundary(prev_text: str, curr_text: str, current_doc_type: str=None) -> bool:
    if not prev_text or not curr_text:
        return False
    prev_sample = prev_text[-500:] if len(prev_text) > 500 else prev_text
    curr_sample = curr_text[:500] if len(curr_text) > 500 else curr_text
    prompt = f"""Determine if these two pages are from the SAME pharmaceutical document.\n\nCurrent document type: {current_doc_type or 'Unknown'}\n\nA NEW document starts when the page has:\n- A different document title or heading (e.g., "Certificate of Quality"\n  vs "Packaging Specification" vs "Material Description Sheet")\n- A completely different topic or subject matter\n- Its own header with a new document number or reference\n\nPages belong to the SAME document when:\n- The second page says "continued" or "page 2 of 2"\n- The content directly continues the previous page's discussion\n- They share the same document number or title\n\nEnd of Previous Page:\n...{prev_sample}\n\nStart of Current Page:\n{curr_sample}...\n\nAnswer ONLY 'Yes' if same document or 'No' if different document."""
    try:
        response = gemini_model.generate_content(prompt)
        return response.text.strip().lower().startswith('yes')
    except Exception as e:
        print(f'Boundary detection error: {e}')
        return True

def extract_and_analyze_pdf(pdf_file) -> Tuple[List[PageInfo], List[LogicalDocument]]:
    print('Starting PDF extraction and analysis...')
    if isinstance(pdf_file, dict) and 'content' in pdf_file:
        doc = fitz.open(stream=pdf_file['content'], filetype='pdf')
    elif hasattr(pdf_file, 'read'):
        doc = fitz.open(stream=pdf_file.read(), filetype='pdf')
    else:
        doc = fitz.open(pdf_file)
    pages_info = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if not text.strip():
            print(f'  Page {i}: No text found, attempting OCR...')
            try:
                pix = page.get_pixmap()
                img_data = pix.tobytes('png')
                from PIL import Image
                import pytesseract
                import io
                img = Image.open(io.BytesIO(img_data))
                text = pytesseract.image_to_string(img)
                print(f'  Page {i}: OCR extracted {len(text)} characters')
            except Exception as e:
                print(f'  Page {i}: OCR failed - {e}')
                text = ''
        pages_info.append(PageInfo(page_num=i, text=text))
    doc.close()
    if not pages_info:
        raise ValueError('No text could be extracted from PDF')
    print(f'Extracted {len(pages_info)} pages')
    print('Analyzing document structure...')
    logical_docs = []
    current_doc_type = None
    current_doc_pages = []
    doc_counter = 0
    for i, page_info in enumerate(pages_info):
        if i == 0:
            current_doc_type = classify_document_type(page_info.text)
            page_info.doc_type = current_doc_type
            page_info.page_in_doc = 0
            current_doc_pages = [page_info]
            print(f'  Page {i}: New document detected - {current_doc_type}')
        else:
            prev_text = pages_info[i - 1].text
            is_same = detect_document_boundary(prev_text, page_info.text, current_doc_type)
            if is_same:
                page_info.doc_type = current_doc_type
                page_info.page_in_doc = len(current_doc_pages)
                current_doc_pages.append(page_info)
            else:
                logical_doc = LogicalDocument(doc_id=f'doc_{doc_counter}', doc_type=current_doc_type, page_start=current_doc_pages[0].page_num, page_end=current_doc_pages[-1].page_num, text='\n\n'.join([p.text for p in current_doc_pages]))
                logical_docs.append(logical_doc)
                doc_counter += 1
                current_doc_type = classify_document_type(page_info.text)
                page_info.doc_type = current_doc_type
                page_info.page_in_doc = 0
                current_doc_pages = [page_info]
                print(f'  Page {i}: New document detected - {current_doc_type}')
    if current_doc_pages:
        logical_doc = LogicalDocument(doc_id=f'doc_{doc_counter}', doc_type=current_doc_type, page_start=current_doc_pages[0].page_num, page_end=current_doc_pages[-1].page_num, text='\n\n'.join([p.text for p in current_doc_pages]))
        logical_docs.append(logical_doc)
    print(f'Identified {len(logical_docs)} logical documents')
    for ld in logical_docs:
        print(f'   - {ld.doc_type}: Pages {ld.page_start}-{ld.page_end}')
    return (pages_info, logical_docs)

def chunk_document_with_metadata(logical_doc: LogicalDocument, chunk_size: int=500, overlap: int=100) -> List[ChunkMetadata]:
    chunks_metadata = []
    words = logical_doc.text.split()
    if len(words) <= chunk_size:
        chunk_meta = ChunkMetadata(chunk_id=f'{logical_doc.doc_id}_chunk_0', doc_id=logical_doc.doc_id, doc_type=logical_doc.doc_type, chunk_index=0, page_start=logical_doc.page_start, page_end=logical_doc.page_end, text=logical_doc.text)
        chunks_metadata.append(chunk_meta)
    else:
        stride = chunk_size - overlap
        for i, start_idx in enumerate(range(0, len(words), stride)):
            end_idx = min(start_idx + chunk_size, len(words))
            chunk_text = ' '.join(words[start_idx:end_idx])
            chunk_position = start_idx / len(words)
            page_range = logical_doc.page_end - logical_doc.page_start
            relative_page = int(chunk_position * page_range)
            chunk_page_start = logical_doc.page_start + relative_page
            chunk_page_end = min(chunk_page_start + 1, logical_doc.page_end)
            chunk_meta = ChunkMetadata(chunk_id=f'{logical_doc.doc_id}_chunk_{i}', doc_id=logical_doc.doc_id, doc_type=logical_doc.doc_type, chunk_index=i, page_start=chunk_page_start, page_end=chunk_page_end, text=chunk_text)
            chunks_metadata.append(chunk_meta)
            if end_idx >= len(words):
                break
    return chunks_metadata

def chunk_with_llama_index(logical_doc: LogicalDocument, chunk_size: int=500, chunk_overlap: int=100) -> List[Document]:
    doc = Document(text=logical_doc.text, metadata={'doc_id': logical_doc.doc_id, 'doc_type': logical_doc.doc_type, 'page_start': logical_doc.page_start, 'page_end': logical_doc.page_end, 'source': f'{logical_doc.doc_type}_document'})
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, paragraph_separator='\n\n', separator=' ')
    nodes = splitter.get_nodes_from_documents([doc])
    chunks_metadata = []
    for i, node in enumerate(nodes):
        chunk_meta = ChunkMetadata(chunk_id=f'{logical_doc.doc_id}_chunk_{i}', doc_id=logical_doc.doc_id, doc_type=logical_doc.doc_type, chunk_index=i, page_start=node.metadata.get('page_start', logical_doc.page_start), page_end=node.metadata.get('page_end', logical_doc.page_end), text=node.text)
        chunks_metadata.append(chunk_meta)
    return chunks_metadata

def process_all_documents(logical_docs: List[LogicalDocument], use_llama_index: bool=False) -> List[ChunkMetadata]:
    all_chunks = []
    for logical_doc in logical_docs:
        if use_llama_index:
            chunks = chunk_with_llama_index(logical_doc)
        else:
            chunks = chunk_document_with_metadata(logical_doc)
        logical_doc.chunks = chunks
        all_chunks.extend(chunks)
        print(f'  {logical_doc.doc_type}: Created {len(chunks)} chunks')
    return all_chunks

def predict_query_document_type(query: str) -> Tuple[str, float]:
    prompt = f'Analyze this query and predict which pharmaceutical document type\nwould most likely contain the answer.\n\nQuery: "{query}"\n\nChoose the MOST LIKELY type from:\n- Cover Letter: Formal letters about product information or storage conditions\n- Certificate Of Quality: Lot numbers, manufacture/expiration dates, test results\n- Packaging Specification: Packaging components, materials, part numbers\n- Bse/Tse Declaration: Animal-origin material declarations, TSE compliance\n- Material Description: Materials of construction, sterilization compatibility\n- Supplier Qualification: Supplier audits, ISO certifications, approved products\n- Chain Of Custody: Manufactured assemblies, traceability, shipment flow\n- Other: General or unclear queries\n\nRespond in JSON format:\n{{"type": "DocumentType", "confidence": 0.85}}\n\nConfidence should be between 0.0 and 1.0'
    try:
        response = gemini_model.generate_content(prompt)
        result = json.loads(response.text.strip())
        predicted = result.get('type', 'Other')
        confidence = result.get('confidence', 0.5)
        return (clean_doc_type(predicted), confidence)
    except Exception as e:
        print(f'Query routing error: {e}')
        return ('Other', 0.0)

class IntelligentRetriever:

    def __init__(self):
        self.index = None
        self.chunks_metadata = []
        self.doc_type_indices = {}

    def build_indices(self, chunks_metadata: List[ChunkMetadata]):
        print('Building vector indices...')
        self.chunks_metadata = chunks_metadata
        texts = [chunk.text for chunk in chunks_metadata]
        embeddings = embed_model.encode(texts, show_progress_bar=True)
        for i, chunk in enumerate(chunks_metadata):
            chunk.embedding = embeddings[i]
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        doc_types = set((chunk.doc_type for chunk in chunks_metadata))
        for doc_type in doc_types:
            type_indices = [i for i, chunk in enumerate(chunks_metadata) if chunk.doc_type == doc_type]
            if type_indices:
                type_embeddings = embeddings[type_indices]
                type_index = faiss.IndexFlatL2(dim)
                type_index.add(type_embeddings)
                self.doc_type_indices[doc_type] = {'index': type_index, 'mapping': type_indices}
        print(f'Indexed {len(chunks_metadata)} chunks across {len(doc_types)} document types')

    def retrieve(self, query: str, k: int=4, filter_doc_type: Optional[str]=None, auto_route: bool=True) -> List[Tuple[ChunkMetadata, float]]:
        query_embedding = embed_model.encode([query])
        if filter_doc_type and filter_doc_type in self.doc_type_indices:
            type_data = self.doc_type_indices[filter_doc_type]
            D, I = type_data['index'].search(query_embedding, k)
            chunk_indices = [type_data['mapping'][i] for i in I[0]]
            distances = D[0]
        elif auto_route:
            predicted_type, confidence = predict_query_document_type(query)
            print(f'Query routed to: {predicted_type} (confidence: {confidence:.2f})')
            if confidence > 0.7 and predicted_type in self.doc_type_indices:
                type_data = self.doc_type_indices[predicted_type]
                D, I = type_data['index'].search(query_embedding, k)
                chunk_indices = [type_data['mapping'][i] for i in I[0]]
                distances = D[0]
            else:
                D, I = self.index.search(query_embedding, k)
                chunk_indices = I[0]
                distances = D[0]
        else:
            D, I = self.index.search(query_embedding, k)
            chunk_indices = I[0]
            distances = D[0]
        max_dist = max(distances) if len(distances) > 0 else 1.0
        scores = [(max_dist - d) / max_dist for d in distances]
        results = [(self.chunks_metadata[i], scores[idx]) for idx, i in enumerate(chunk_indices)]
        return results

def generate_answer_with_sources(query: str, retrieved_chunks: List[Tuple[ChunkMetadata, float]]) -> Dict:
    if not retrieved_chunks:
        return {'answer': "I couldn't find relevant information to answer your question.", 'sources': [], 'confidence': 0.0}
    context_parts = []
    sources = []
    for chunk_meta, score in retrieved_chunks:
        context_parts.append(f'[From {chunk_meta.doc_type}, Pages {chunk_meta.page_start}-{chunk_meta.page_end}]')
        context_parts.append(chunk_meta.text)
        context_parts.append('')
        sources.append({'doc_type': chunk_meta.doc_type, 'pages': f'{chunk_meta.page_start}-{chunk_meta.page_end}', 'relevance': f'{score:.2%}', 'preview': chunk_meta.text[:100] + '...'})
    context = '\n'.join(context_parts)
    prompt = f"You are answering questions about pharmaceutical documentation\nincluding certificates of quality, packaging specifications, and compliance\ndeclarations. Use the provided context to answer the question accurately.\nBe specific and cite which document type and pages support your answer.\n\nContext:\n{context}\n\nQuestion: {query}\n\nInstructions:\n1. Answer based ONLY on the provided context\n2. Mention which document type(s) contain the information\n3. Be concise but complete\n4. If the context doesn't contain enough information, say so\n\nAnswer:"
    try:
        response = gemini_model.generate_content(prompt)
        answer = response.text.strip()
        avg_score = sum((s for _, s in retrieved_chunks)) / len(retrieved_chunks)
        return {'answer': answer, 'sources': sources, 'confidence': avg_score, 'chunks_used': len(retrieved_chunks)}
    except Exception as e:
        print(f'Answer generation error: {e}')
        return {'answer': f'Error generating answer: {str(e)}', 'sources': sources, 'confidence': 0.0}

class EnhancedDocumentStore:

    def __init__(self):
        self.pages_info = []
        self.logical_docs = []
        self.chunks_metadata = []
        self.retriever = IntelligentRetriever()
        self.is_ready = False
        self.processing_stats = {}
        self.filename = None

    def process_pdf(self, pdf_file, filename: str='document.pdf'):
        self.filename = filename
        self.is_ready = False
        start_time = datetime.now()
        try:
            self.pages_info, self.logical_docs = extract_and_analyze_pdf(pdf_file)
            self.chunks_metadata = process_all_documents(self.logical_docs)
            self.retriever.build_indices(self.chunks_metadata)
            process_time = (datetime.now() - start_time).total_seconds()
            self.processing_stats = {'filename': filename, 'total_pages': len(self.pages_info), 'documents_found': len(self.logical_docs), 'total_chunks': len(self.chunks_metadata), 'document_types': list(set((doc.doc_type for doc in self.logical_docs))), 'processing_time': f'{process_time:.1f}s'}
            self.is_ready = True
            return (True, self.processing_stats)
        except Exception as e:
            return (False, {'error': str(e)})

    def query(self, question: str, filter_type: Optional[str]=None, auto_route: bool=True, k: int=4) -> Dict:
        if not self.is_ready:
            return {'answer': 'Please upload and process a PDF first.', 'sources': [], 'confidence': 0.0}
        retrieved = self.retriever.retrieve(question, k=k, filter_doc_type=filter_type, auto_route=auto_route)
        result = generate_answer_with_sources(question, retrieved)
        result['filter_used'] = filter_type or ('auto' if auto_route else 'none')
        return result

    def get_document_structure(self) -> List[Dict]:
        if not self.logical_docs:
            return []
        structure = []
        for doc in self.logical_docs:
            structure.append({'id': doc.doc_id, 'type': doc.doc_type, 'pages': f'{doc.page_start + 1}-{doc.page_end + 1}', 'chunks': len(doc.chunks) if doc.chunks else 0, 'preview': doc.text[:200] + '...' if len(doc.text) > 200 else doc.text})
        return structure
doc_store = EnhancedDocumentStore()

def process_pdf_handler(pdf_file):
    if pdf_file is None:
        return ('Please upload a PDF file', None, gr.update(choices=['All']))
    success, stats = doc_store.process_pdf(pdf_file, filename=pdf_file.split('/')[-1] if isinstance(pdf_file, str) else getattr(pdf_file, 'name', 'pharma-blob-sample.pdf'))
    if success:
        status_msg = f"\n**Successfully Processed:**\n- File: {stats['filename']}\n- Pages: {stats['total_pages']}\n- Documents Found: {stats['documents_found']}\n- Chunks Created: {stats['total_chunks']}\n- Types: {', '.join(stats['document_types'])}\n- Time: {stats['processing_time']}\n"
        structure = doc_store.get_document_structure()
        structure_display = '\n'.join([f"- **{doc['type']}** (Pages {doc['pages']}): {doc['chunks']} chunks" for doc in structure])
        doc_types = ['All'] + stats['document_types']
        return (status_msg, structure_display, gr.update(choices=doc_types, value='All'))
    else:
        return (f"Error: {stats.get('error', 'Unknown error')}", None, gr.update(choices=['All']))

def chat_handler(message, history, doc_filter, auto_route, num_chunks):
    if not doc_store.is_ready:
        response = 'Please upload and process a pharmaceutical PDF document first.'
        return history + [{'role': 'user', 'content': message}, {'role': 'assistant', 'content': response}]
    filter_type = None if doc_filter == 'All' else doc_filter
    result = doc_store.query(message, filter_type=filter_type, auto_route=auto_route and filter_type is None, k=num_chunks)
    response = f"{result['answer']}\n\n"
    if result['sources']:
        response += '**Sources:**\n'
        for src in result['sources']:
            response += f"- {src['doc_type']} (Pages {src['pages']}) - Relevance: {src['relevance']}\n"
    response += f"\n*Confidence: {result['confidence']:.1%} | Filter: {result['filter_used']}*"
    return history + [{'role': 'user', 'content': message}, {'role': 'assistant', 'content': response}]

def create_interface():
    with gr.Blocks(title='Pharmaceutical Document Q&A System') as demo:
        gr.Markdown('\n        # Pharmaceutical Document Q&A System\n        ### Intelligent Multi-Document Analysis with Advanced RAG Pipeline\n        Upload a pharmaceutical blob PDF (e.g. pharma-blob-sample.pdf) to identify\n        document types, build a searchable index, and ask questions in natural language.\n        ')
        with gr.Row():
            with gr.Column(scale=2):
                pdf_input = gr.File(label='Upload Pharmaceutical PDF', file_types=['.pdf'], type='filepath')
                with gr.Row():
                    process_btn = gr.Button('Process Document', variant='primary', size='lg', scale=2)
                    clear_all_btn = gr.Button('Clear All', variant='secondary', size='lg', scale=1)
            with gr.Column(scale=1):
                gr.Markdown('### Document Info')
                status_output = gr.Markdown(value='Waiting for PDF upload...')
                structure_output = gr.Markdown(value='', label='Document Structure')
                gr.Markdown('### Retrieval Settings')
                doc_filter = gr.Dropdown(choices=['All'], value='All', label='Document Type Filter', info='Filter search to a specific pharmaceutical document type')
                auto_route = gr.Checkbox(value=False, label='Auto-Route Queries', info='Automatically detect the most relevant document type')
                num_chunks = gr.Slider(minimum=1, maximum=10, value=4, step=1, label='Chunks to Retrieve')
            with gr.Column(scale=2):
                gr.Markdown('### Ask Questions')
                chatbot = gr.Chatbot(label='Conversation', height=500, elem_id='chatbot', show_label=False)
                with gr.Row():
                    msg_input = gr.Textbox(label='Ask a question', placeholder='e.g., What is the lot number? What sterilization method was used?', scale=4, show_label=False)
                    send_btn = gr.Button('Send', scale=1, variant='primary')
                with gr.Row():
                    clear_chat_btn = gr.Button('Clear Chat', size='sm', scale=1)
                    example_btn1 = gr.Button('Summarise this document', size='sm', scale=1)
                    example_btn2 = gr.Button('Find lot numbers', size='sm', scale=1)
        with gr.Row():
            status_bar = gr.Markdown(value='**Status:** Ready | **Documents:** 0 | **Chunks:** 0', elem_id='status_bar')

        def update_status_bar():
            if doc_store.is_ready:
                stats = doc_store.processing_stats
                return f"**Status:** Ready | **Documents:** {stats.get('documents_found', 0)} | **Chunks:** {stats.get('total_chunks', 0)}"
            return '**Status:** Ready | **Documents:** 0 | **Chunks:** 0'

        def clear_all():
            global doc_store
            doc_store = EnhancedDocumentStore()
            return (None, 'Waiting for PDF upload...', '', gr.update(choices=['All'], value='All'), [], '', update_status_bar())

        def process_pdf_with_status(pdf_file):
            status, structure, filter_update = process_pdf_handler(pdf_file)
            status_bar_text = update_status_bar()
            return (status, structure, filter_update, status_bar_text)

        def chat_with_status(message, history, doc_filter, auto_route, num_chunks):
            new_history = chat_handler(message, history, doc_filter, auto_route, num_chunks)
            status_bar_text = update_status_bar()
            return (new_history, status_bar_text)

        def ask_summary(history):
            return chat_handler('Can you provide a summary of the main points in this document?', history, doc_filter.value, auto_route.value, num_chunks.value)

        def ask_lot_numbers(history):
            return chat_handler('What lot numbers or batch numbers are mentioned in these documents?', history, doc_filter.value, auto_route.value, num_chunks.value)
        process_btn.click(fn=process_pdf_with_status, inputs=[pdf_input], outputs=[status_output, structure_output, doc_filter, status_bar])
        clear_all_btn.click(fn=clear_all, outputs=[pdf_input, status_output, structure_output, doc_filter, chatbot, msg_input, status_bar])
        msg_input.submit(fn=chat_with_status, inputs=[msg_input, chatbot, doc_filter, auto_route, num_chunks], outputs=[chatbot, status_bar]).then(lambda: '', outputs=[msg_input])
        send_btn.click(fn=chat_with_status, inputs=[msg_input, chatbot, doc_filter, auto_route, num_chunks], outputs=[chatbot, status_bar]).then(lambda: '', outputs=[msg_input])
        clear_chat_btn.click(lambda: [], outputs=[chatbot])
        example_btn1.click(fn=ask_summary, inputs=[chatbot], outputs=[chatbot]).then(fn=update_status_bar, outputs=[status_bar])
        example_btn2.click(fn=ask_lot_numbers, inputs=[chatbot], outputs=[chatbot]).then(fn=update_status_bar, outputs=[status_bar])
    return demo
if __name__ == '__main__':
    demo = create_interface()
    demo.launch(debug=True)
    