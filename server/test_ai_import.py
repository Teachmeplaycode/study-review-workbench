import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.ai_import import AiImportService, AiSettingsInput, chunk_text, create_ai_router, normalize_batch, normalize_source_labels
from server.question_type_review import classify_question, parse_type_review


@pytest.mark.parametrize(('letter', 'kind'), [('G', 'calculation'), ('H', 'drawing'), ('I', 'proof'), ('F', None)])
def test_specialized_type_review_accepts_local_and_cloud_letters(letter, kind):
    async def run():
        call = {'token': f' {letter}', 'logprob': -0.2}

        def handler(request):
            payload = json.loads(request.content)
            assert payload['options']['num_predict'] == 1
            return httpx.Response(200, json={'logprobs': [{**call, 'top_logprobs': [call]}]})

        async with httpx.AsyncClient(base_url='http://ollama.test', transport=httpx.MockTransport(handler)) as client:
            assert await classify_question(client, {'stem': '数学作答题', 'options': []}) == kind

    assert parse_type_review(json.dumps({'letter': letter})) == kind
    asyncio.run(run())


def test_specialized_import_preserves_formulas_and_separate_reference_material():
    questions = [
        {'type': 'calculation', 'stem': '计算 ∫₀¹ x² dx。', 'answer': '原函数 x³/3；代入上下限得 1/3。',
         'explanation': '写对原函数与代入步骤各得一半分。', 'answerSource': 'source'},
        {'type': 'drawing', 'stem': '根据给出的数据绘制散点图。', 'answer': '',
         'warnings': ['原题附图不可辨认'], 'answerSource': 'missing'},
        {'type': 'proof', 'stem': '设 n 为整数，证明 n(n+1) 是偶数。',
         'answer': '连续整数 n 和 n+1 中一个是偶数，所以乘积是偶数。',
         'explanation': '说明连续整数的奇偶性与整除关系。', 'answerSource': 'source'},
    ]
    parsed = normalize_batch(json.dumps({'questions': questions, 'hasMore': False}))['questions']
    normalize_source_labels(parsed)
    assert [q['sourceLabel'] for q in parsed] == ['计算题 1', '作图题 1', '证明题 1']
    for source, question in zip(questions, parsed):
        assert all(question[key] == source[key] for key in ('type', 'stem', 'answer', 'answerSource'))
        assert question['explanation'] == source.get('explanation', '')
        assert question['options'] == [] and question['blankAnswers'] == []
    assert '原题附图不可辨认' in parsed[1]['warnings']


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


def test_english_reading_chunks_keep_questions_with_their_passage():
    text = 'Reading Comprehension\nPassage 1\n' + 'A long first passage. ' * 10 + '\n1. First question?\n2. Second question?\nPassage 2\nAnother article.\n3. Third question?'
    chunks = chunk_text(text, target=90)
    assert len(chunks) == 2
    assert all(value in chunks[0] for value in ('A long first passage.', '1. First question?', '2. Second question?'))
    assert all(value in chunks[1] for value in ('Reading Comprehension', 'Another article.', '3. Third question?'))


def test_split_english_vocabulary_chunks_keep_section_and_answer_pairs():
    text = '## Vocabulary\n' + '\n'.join(f'Translate the word number {i}.\nAnswer: word {i}' for i in range(10))
    chunks = chunk_text(text, target=100)
    assert len(chunks) > 1
    assert all(chunk.startswith('## Vocabulary\n') for chunk in chunks)
    assert sum(chunk.count('Answer:') for chunk in chunks) == 10
    assert all(chunk.rstrip().splitlines()[-1].startswith('Answer:') for chunk in chunks)


def test_english_reference_aliases_are_positional_and_only_from_source():
    items = [
        {'type': 'vocabulary', 'stem': 'Translate “发现”.', 'answer': ' discover ', 'answerSource': 'source'},
        {'type': 'passage_cloze', 'stem': 'I ______ home and ______ her.', 'answerSource': 'source',
         'blankAnswers': [[' went ', 'returned', 'went'], ['met']]},
        {'type': 'passage_cloze', 'stem': 'I ______ home and ______ her.', 'answer': 'went, met', 'answerSource': 'source',
         'blankAnswers': [['went']]},
        {'type': 'vocabulary', 'stem': 'Translate “找出”.', 'answer': 'find out', 'answerSource': 'ai',
         'blankAnswers': [['find out']]},
        {'type': 'writing', 'stem': 'Write about your day.', 'answer': 'A sample.', 'answerSource': 'source',
         'blankAnswers': [['A sample.']]},
    ]
    vocabulary, cloze, incomplete, guess, writing = normalize_batch(json.dumps({'questions': items, 'hasMore': False}))['questions']
    assert vocabulary['blankAnswers'] == [['discover']]
    assert cloze['blankAnswers'] == [['went', 'returned'], ['met']]
    assert cloze['answer'] == 'went / returned；met' and cloze['answerSource'] == 'source'
    assert incomplete['blankAnswers'] == [] and any('自评' in warning for warning in incomplete['warnings'])
    assert guess['blankAnswers'] == [] and guess['answerSource'] == 'ai'
    assert writing['blankAnswers'] == []
    normalize_source_labels([vocabulary, cloze])
    assert [q['sourceLabel'] for q in (vocabulary, cloze)] == ['词汇 1', '完形填空 1']


@pytest.mark.parametrize("kind", ["reading", "passage_cloze"])
def test_reading_and_cloze_choices_require_a_source_key(kind):
    item = {'type': kind, 'stem': 'Which form is correct?',
            'options': ['a. They are', 'b. They is'], 'answer': ['a'], 'answerSource': 'source'}
    raw = json.dumps({'questions': [item, {**item, 'answerSource': 'ai'}], 'hasMore': False})
    source, guessed = normalize_batch(raw)['questions']
    assert [option['label'] for option in source['options']] == ['A', 'B']
    assert source['answer'] == 'A'
    assert guessed['answer'] == '' and guessed['answerSource'] == 'missing'
    generated, _ = normalize_batch(raw, generated=True)['questions']
    assert generated['answer'] == 'A' and generated['answerSource'] == 'ai'


def test_open_reading_keeps_reference_even_when_options_are_unusable():
    item = {'type': 'reading', 'stem': 'Why did the character leave?', 'answer': 'She had a train to catch.',
            'answerSource': 'source'}
    raw = json.dumps({'questions': [item, {**item, 'options': ['A. She was tired.']}], 'hasMore': False})
    open_reading, incomplete = normalize_batch(raw)['questions']
    for question in (open_reading, incomplete):
        assert question['type'] == 'reading' and question['options'] == []
        assert question['answer'] == item['answer']
    assert '选项不完整' in incomplete['warnings'][0]


def test_language_import_does_not_send_questions_to_generic_type_review(tmp_path):
    async def run():
        item = {'type': 'vocabulary', 'stem': 'Translate “发现”.', 'answer': 'discover', 'answerSource': 'source'}

        def handler(request):
            assert request.url.path == '/chat/completions'
            return response_for({'questions': [item], 'hasMore': False})

        service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey='mock-test-key', localTypeReview=True))
        job = await service.create_job('words.md', '1. Translate “发现”.\nAnswer: discover')
        await service.tasks[job['id']]
        completed = service.get_job(job['id'])
        assert completed['status'] == 'complete', completed['error']
        assert completed['result']['typeReview']['total'] == 0
        assert completed['result']['questions'][0]['type'] == 'vocabulary'

    asyncio.run(run())


def test_settings_are_masked_and_empty_key_clears_environment_key(tmp_path):
    service = AiImportService(tmp_path / 'ai.sqlite')
    saved = service.save_settings(AiSettingsInput(apiKey='test-secret-only', model='deepseek-flash'))
    assert saved['hasApiKey']
    assert 'test-secret-only' not in json.dumps(saved)
    service.save_settings(AiSettingsInput(apiKey=''))
    assert not service.settings()['hasApiKey']


@pytest.mark.parametrize('ollama_available', [True, False])
def test_type_review_uses_local_model_or_cloud_fallback(tmp_path, ollama_available):
    async def run():
        def handler(request):
            if request.url.path == '/chat/completions':
                if json.loads(request.content)['model'] == 'cloud-review-test':
                    assert not ollama_available
                    return response_for({'letter': 'D'})
                return response_for(batch())
            if request.url.path == '/api/version':
                return httpx.Response(200, json={'version': 'test'})
            if request.url.path == '/api/tags':
                return httpx.Response(200, json={'models': [{'name': 'qwen3.5:9b'}] if ollama_available else []})
            assert request.url == httpx.URL('http://127.0.0.1:11434/api/chat')
            assert 'authorization' not in request.headers
            payload = json.loads(request.content)
            assert payload['model'] == 'qwen3.5:9b'
            assert payload['options']['num_predict'] == 1
            assert payload['logprobs'] and not payload['think']
            data = json.loads(payload['messages'][1]['content'])
            assert set(data) == {'题干', '选项'}
            assert data['选项'] == ['A. 误差', 'B. 最大间隔']
            assert ollama_available
            alternatives = [
                {'token': 'D', 'logprob': -0.9},
                {'token': ' D', 'logprob': -0.8},
                {'token': 'A', 'logprob': -2.3},
            ]
            return httpx.Response(200, json={'logprobs': [{**alternatives[1], 'top_logprobs': alternatives}]})

        service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
        assert not service.settings()['localTypeReview']
        service.save_settings(AiSettingsInput(apiKey='mock-test-key', localTypeReview=True,
                                              typeReviewProvider='ollama', typeReviewApiModel='cloud-review-test'))
        assert service.save_settings(AiSettingsInput())['localTypeReview']
        job = await service.create_job('questions.txt', '题干\nA. 误差\nB. 最大间隔')
        await service.tasks[job['id']]
        completed = service.get_job(job['id'])
        assert completed['status'] == 'complete'
        result = completed['result']
        assert result['typeReview'] == {'reviewed': 1, 'classified': 1, 'total': 1, 'interrupted': False}
        question = result['questions'][0]
        assert question.get('suggestedType') == 'short'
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


@pytest.mark.parametrize(('route', 'opt_in', 'provider', 'expects_search'), [
    ('file', True, 'deepseek', True),
    ('text', True, 'deepseek', True),
    ('file', False, 'deepseek', False),
    ('file', True, 'openai', False),
])
def test_material_import_passes_opt_in_search_to_generation(tmp_path, monkeypatch, route, opt_in, provider, expects_search):
    from server import study_agent, web_check

    searches = []

    def handler(request):
        assert request.url.path == '/chat/completions'
        return response_for({'points': [{'title': '支持向量机', 'summary': '最大间隔分类。'}], 'hasMore': False})

    async def search(client, settings, query, *, count, content_limit):
        assert settings['provider'] == 'deepseek' and not settings['webSearch']
        assert (count, content_limit) == (3, 3000)
        searches.append(query)
        return [{'url': 'https://example.com/exercises'}]

    async def generate_questions(chat, points, per_point, types, progress, *, search_exercises=None, writing_language=None):
        if search_exercises:
            assert await search_exercises(points[0]['title']) == [{'url': 'https://example.com/exercises'}]
        return [], []

    monkeypatch.setattr(web_check, 'search', search)
    monkeypatch.setattr(study_agent, 'generate_questions', generate_questions)
    service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
    service.save_settings(AiSettingsInput(provider=provider, apiKey='mock-test-key', webSearch=False))
    app = FastAPI()
    app.include_router(create_ai_router(service))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            if route == 'file':
                data = {'mode': 'material', **({'search': 'true'} if opt_in else {})}
                response = await client.post('/api/ai/imports', files={'file': ('notes.txt', '最大间隔分类。')}, data=data)
            else:
                response = await client.post('/api/ai/imports/text', json={'mode': 'material', 'text': '最大间隔分类。', 'search': opt_in})
            assert response.status_code == 202
            job_id = response.json()['id']
            task = service.tasks.get(job_id)
            if task:
                await task
            completed = (await client.get(f'/api/ai/imports/{job_id}')).json()
            assert completed['status'] == 'complete', completed['error']
            assert completed['result']['knowledge'][0]['title'] == '支持向量机'
            assert any('联网找题需要配置 DeepSeek' in warning for warning in completed['result'].get('importWarnings', [])) == (opt_in and not expects_search)

    asyncio.run(run())
    assert searches == (['支持向量机'] if expects_search else [])
