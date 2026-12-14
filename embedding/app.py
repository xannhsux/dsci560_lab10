"""Streamlit client for the asynchronous semantic retrieval service."""
import os

from dotenv import load_dotenv
import requests
import streamlit as st

load_dotenv()
BASE_URL = os.getenv('RAG_API_URL', 'http://localhost:8010').rstrip('/')
KEY = os.getenv('RAG_API_KEY', '')
HEADERS = {'Authorization': 'Bearer ' + KEY} if KEY else {}


def call(method, path, **kwargs):
    response = requests.request(method, BASE_URL + path, headers=HEADERS, timeout=120, **kwargs)
    if not response.ok:
        try:
            detail = response.json().get('detail', response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f'{response.status_code}: {detail}')
    return response.json()


def main():
    st.set_page_config(page_title='FAISS RAG Chatbot', page_icon='📚')
    st.title('FAISS RAG Chatbot')
    st.caption('Local semantic embeddings, asynchronous indexing, and source-linked retrieval.')
    st.session_state.setdefault('jobs', {})
    st.session_state.setdefault('messages', [])
    with st.sidebar:
        st.header('Documents')
        uploads = st.file_uploader('Upload PDFs or text files', type=['pdf', 'txt'], accept_multiple_files=True)
        if st.button('Submit documents', disabled=not uploads):
            for upload in uploads:
                try:
                    if upload.name.lower().endswith('.pdf'):
                        job = call('POST', '/documents/pdf', files={'file': (upload.name, upload.getvalue(), 'application/pdf')})
                    else:
                        job = call('POST', '/documents', json={'filename': upload.name, 'text': upload.getvalue().decode('utf-8')})
                    st.session_state.jobs[job['job_id']] = upload.name
                    st.success(f'Queued {upload.name}')
                except (requests.RequestException, RuntimeError, UnicodeError) as exc:
                    st.error(str(exc))
        if st.button('Refresh job status'):
            for job_id, filename in st.session_state.jobs.items():
                try:
                    job = call('GET', '/jobs/' + job_id)
                    st.write(f'{filename}: {job["state"]}')
                    if job.get('error'):
                        st.warning(job['error'])
                except (requests.RequestException, RuntimeError) as exc:
                    st.error(str(exc))
        generate = st.checkbox('Generate an answer with the configured LLM', value=False)
        st.caption('Wait for jobs to become ready. Generation requires backend model configuration.')
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.write(message['content'])
    question = st.chat_input('Ask about your indexed documents')
    if question:
        st.session_state.messages.append({'role': 'user', 'content': question})
        with st.chat_message('user'):
            st.write(question)
        with st.chat_message('assistant'):
            try:
                result = call('POST', '/answer' if generate else '/search', json={'query': question, 'k': 4})
                content = result.get('answer', 'Retrieved passages:')
                st.write(content)
                for i, hit in enumerate(result['hits'], 1):
                    with st.expander(f'[{i}] {hit["filename"]} · chunk {hit["chunk_id"]} · score {hit["score"]:.3f}'):
                        st.write(hit['text'])
                st.session_state.messages.append({'role': 'assistant', 'content': content})
            except (requests.RequestException, RuntimeError) as exc:
                st.error(str(exc))


if __name__ == '__main__':
    main()
