import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.ai_import import AiImportService, AiSettingsInput, chunk_text, create_ai_router, normalize_batch, normalize_source_labels


def batch(answer='B', kind='choice'):
    return {'questions': [{'type': kind, 'stem': 'SVM 的核心思想是什么？', 'options': [{'label': 'A', 'text': '误差'}, {'label': 'B', 'text': '最大间隔'}] if kind == 'choice' else [], 'answer': answer, 'answerSource': 'source', 'explanation': '寻找最大分类间隔', 'sourceLabel': '选择题 1'}], 'hasMore': False}


def response_for(value):
    return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value, ensure_ascii=False)}}]})


def test_validates_questions_and_keeps_generated_answers_explicit():
    value = batch()
    value['questions'][0]['answerSource'] = 'ai'
    result = normalize_batch(json.dumps(value))['questions'][0]
    assert result['answer'] == 'B'
    assert result['explanation'] == '寻找最大分类间隔'
    assert 'AI' in result['warnings'][0]
    with pytest.raises(ValueError, match='不匹配'):
        normalize_batch(json.dumps(batch(answer='C')))
    with pytest.raises(ValueError, match='hasMore'):
        normalize_batch('{"questions":[]}')


def test_unknown_answers_stay_unscored():
    question = normalize_batch(json.dumps(batch(answer='')))['questions'][0]
    assert question['answerSource'] == 'missing'
    assert '自评' in question['warnings'][0]


def test_repeated_chunk_labels_are_numbered_in_document_order():
    questions = [{'type': 'blank', 'sourceLabel': '填空题 1'}, {'type': 'blank', 'sourceLabel': '填空题 1'}]
    normalize_source_labels(questions)
    assert [q['sourceLabel'] for q in questions] == ['填空题 1', '填空题 2']


def test_chunks_keep_unnumbered_answer_pairs_together():
    text = '二、填空题\n' + '\n'.join(f'第{i}题______。\n参考答案：答案{i}' for i in range(20))
    chunks = chunk_text(text, target=80)
    assert len(chunks) > 1
    assert sum(chunk.count('参考答案：') for chunk in chunks) == 20
    assert all(chunk.rstrip().splitlines()[-1].startswith('参考答案：') for chunk in chunks)


def test_settings_are_masked_and_empty_key_clears_environment_key(tmp_path):
    service = AiImportService(tmp_path / 'ai.sqlite')
    saved = service.save_settings(AiSettingsInput(apiKey='test-secret-only', model='deepseek-flash'))
    assert saved['hasApiKey']
    assert 'test-secret-only' not in json.dumps(saved)
    service.save_settings(AiSettingsInput(apiKey=''))
    assert not service.settings()['hasApiKey']


@pytest.mark.parametrize('ollama_available', [True, False])
def test_local_type_review_flags_disagreements_and_preserves_import(tmp_path, ollama_available):
    async def run():
        def handler(request):
            if request.url.path == '/chat/completions':
                return response_for(batch())
            assert request.url == httpx.URL('http://127.0.0.1:11434/api/chat')
            assert 'authorization' not in request.headers
            payload = json.loads(request.content)
            assert payload['model'] == 'qwen3.5:9b'
            assert payload['options']['num_predict'] == 1
            assert payload['logprobs'] and not payload['think']
            data = json.loads(payload['messages'][1]['content'])
            assert set(data) == {'题干', '选项'}
            assert data['选项'] == ['A. 误差', 'B. 最大间隔']
            if not ollama_available:
                raise httpx.ConnectError('Ollama unavailable', request=request)
            alternatives = [
                {'token': 'D', 'logprob': -0.9},
                {'token': ' D', 'logprob': -0.8},
                {'token': 'A', 'logprob': -2.3},
            ]
            return httpx.Response(200, json={'logprobs': [{**alternatives[1], 'top_logprobs': alternatives}]})

        service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
        assert not service.settings()['localTypeReview']
        service.save_settings(AiSettingsInput(apiKey='mock-test-key', localTypeReview=True))
        assert service.save_settings(AiSettingsInput())['localTypeReview']
        job = await service.create_job('questions.txt', '题干\nA. 误差\nB. 最大间隔')
        await service.tasks[job['id']]
        completed = service.get_job(job['id'])
        assert completed['status'] == 'complete'
        result = completed['result']
        assert result['typeReview'] == {'reviewed': int(ollama_available), 'classified': int(ollama_available), 'total': 1, 'interrupted': not ollama_available}
        question = result['questions'][0]
        assert question.get('suggestedType') == ('short' if ollama_available else None)
        assert question['type'] == 'choice' and question['answer'] == 'B'

    asyncio.run(run())


def test_text_import_job_survives_polling_and_pdf_uses_files_contract(tmp_path):
    async def run():
        requests = []
        def handler(request):
            requests.append(request)
            if request.url.path == '/files' and request.method == 'POST':
                body = request.read()
                assert body.index(b'name="purpose"') < body.index(b'name="file"')
                assert b'rich_layout_recognition' in body
                return httpx.Response(200, json={'id': 'file-api-test'})
            if request.method == 'DELETE':
                return httpx.Response(200, json={'deleted': True})
            payload = json.loads(request.content)
            if len(requests) > 1:
                assert any(part.get('file_id') == 'file-api-test' for part in payload['messages'][1]['content'])
            return response_for(batch())
        service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey='mock-test-key'))
        first = await service.create_job('questions.txt', '1. SVM？\nA. 误差\nB. 间隔\n答案：B')
        await service.tasks[first['id']]
        assert service.get_job(first['id'])['result']['questions'][0]['answer'] == 'B'
        requests.clear()
        pdf = await service.create_job('questions.pdf', b'%PDF-1.7 test')
        await service.tasks[pdf['id']]
        assert service.get_job(pdf['id'])['status'] == 'complete'
        assert requests[-1].method == 'DELETE'
        reloaded = AiImportService(tmp_path / 'ai.sqlite')
        assert reloaded.get_job(pdf['id'])['questionCount'] == 1
    asyncio.run(run())


def test_image_input_and_truncated_output_fail_without_partial_import(tmp_path):
    async def run():
        def handler(request):
            payload = json.loads(request.content)
            part = payload['messages'][1]['content'][0]
            assert part['type'] == 'image_url'
            assert part['image_url']['url'].startswith('data:image/png;base64,')
            return httpx.Response(200, json={'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}]})
        service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey='mock-test-key'))
        job = await service.create_job('page.png', b'png-test')
        await service.tasks[job['id']]
        result = service.get_job(job['id'])
        assert result['status'] == 'failed'
        assert '截断' in result['error']
        assert 'result' not in result
    asyncio.run(run())


def test_cancel_waiting_job_never_calls_provider(tmp_path):
    async def run():
        service = AiImportService(tmp_path / 'ai.sqlite')
        service.save_settings(AiSettingsInput(apiKey='mock-test-key'))
        await service.semaphore.acquire()
        job = await service.create_job('pending.txt', '问题')
        await asyncio.sleep(0)
        result = await service.cancel(job['id'])
        assert result['status'] == 'cancelled'
        service.semaphore.release()
    asyncio.run(run())


def test_http_api_rejects_missing_credentials_and_unsupported_files(tmp_path):
    service = AiImportService(tmp_path / 'ai.sqlite')
    service.save_settings(AiSettingsInput(apiKey=''))
    app = FastAPI()
    app.include_router(create_ai_router(service))
    with TestClient(app) as client:
        assert client.post('/api/ai/imports', files={'file': ('empty.txt', b'')}).status_code == 422
        assert client.post('/api/ai/imports', files={'file': ('file.exe', b'test')}).status_code == 415
        assert client.post('/api/ai/imports', files={'file': ('test.txt', b'question')}).status_code == 400
        assert not client.get('/api/ai/settings').json()['hasApiKey']
