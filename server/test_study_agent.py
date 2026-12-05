import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from server.ai_import import AiImportService, AiSettingsInput
from server.answer_assist import AssistInput, clean_output, redact, secrets_for
from server.exercise_search import EXERCISE_PROMPT
from server.main import app
from server.study_agent import KNOWLEDGE_PROMPT, LINK_PROMPT, QUESTION_PROMPT, FROM_QUESTIONS_PROMPT, chunk_material, generate_questions, merge_points, parse_points, resolve_title_links

POINTS = {"points": [
    {"title": "归一化", "chapter": "数据预处理", "summary": "归一化把特征缩放到 [0,1] 区间。", "keyPoints": ["公式为 (x-min)/(max-min)", "对异常值敏感"],
     "terms": ["[0,1]", "异常值", "不存在的术语"], "importance": 3, "related": ["标准化"], "prerequisites": []},
    {"title": "标准化", "summary": "标准化让特征均值为 0、方差为 1。", "keyPoints": ["公式为 (x-μ)/σ"], "terms": ["均值"], "importance": 2,
     "related": ["归一化"], "prerequisites": ["均值与方差"]},
    {"title": "均值与方差", "summary": "均值描述中心，方差描述离散程度。", "keyPoints": ["方差是偏差平方的均值"], "terms": ["离散程度"], "importance": 1},
], "hasMore": False}


def question_batch(user_text):
    refs = [ref for ref in ("k1", "k2", "k3") if f'"id": "{ref}"' in user_text]
    return {"questions": [{"type": "blank", "stem": f"{ref} 对应的缩放区间是______。", "options": [], "answer": "[0,1]", "blankAnswers": [["[0,1]"]],
                           "answerSource": "ai", "sourceLabel": "归一化", "knowledgeIds": [ref]} for ref in refs], "hasMore": False}


def reply(system, user_text):
    if system == KNOWLEDGE_PROMPT:
        return POINTS
    if system == LINK_PROMPT:
        return {"links": [{"from": "k3", "to": "k1", "type": "prerequisite"}, {"from": "k1", "to": "k9", "type": "related"}]}
    if system == QUESTION_PROMPT:
        return question_batch(user_text)
    if system == FROM_QUESTIONS_PROMPT:
        return {"points": [{**POINTS["points"][0], "questionIds": ["q1", "q2", "q99"]}], "hasMore": False}
    raise AssertionError("unexpected prompt")


def deepseek_handler(seen):
    def handler(request):
        payload = json.loads(request.content)
        system = payload["messages"][0]["content"]
        user_text = "\n".join(part.get("text", "") for part in payload["messages"][1]["content"])
        seen.append(system)
        content = json.dumps(reply(system, user_text), ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
    return handler


def test_parse_points_keeps_only_terms_present_in_text():
    point = parse_points(json.dumps(POINTS))["points"][0]
    assert point["terms"] == ["[0,1]", "异常值"]
    assert point["importance"] == 3


def test_generates_only_selected_math_types_with_rubrics():
    async def run():
        examples = [
            {"type": "calculation", "stem": "计算 2、4 的均值。", "answer": "(2+4)/2=3。", "explanation": "先求和，再除以数值个数。"},
            {"type": "drawing", "stem": "在数轴上标出 2、4 与其均值。", "answer": "按顺序标点 2、3、4，中间点标记为均值。", "explanation": "三个点及均值标签。"},
            {"type": "proof", "stem": "证明两个实数的均值等于它们在数轴上的中点坐标。", "answer": "中点到两端等距：m-a=b-m，故 m=(a+b)/2。", "explanation": "由等距关系推出均值公式。"},
        ]
        selected = [item["type"] for item in examples]

        async def chat(system, parts, instruction, parse):
            assert system == QUESTION_PROMPT
            assert all(f"{kind}：" in instruction for kind in selected)
            rows = [{**item, "knowledgeIds": ["k1"], "answerSource": "source"} for item in examples]
            return parse(json.dumps({"questions": rows, "hasMore": False}))

        point = {"id": "p1", "title": "均值", "summary": "均值等于总和除以项数。", "keyPoints": ["两数均值位于数轴中点"], "importance": 1}
        questions, warnings = await generate_questions(chat, [point], 3, selected, lambda **_: None)
        assert [item["type"] for item in questions] == selected
        assert [item["explanation"] for item in questions] == [item["explanation"] for item in examples]
        assert all(item["knowledgeIds"] == ["p1"] and item["answerSource"] == "ai" for item in questions)
        assert warnings == []

    asyncio.run(run())


def test_merge_and_title_links_dedupe_and_resolve():
    points = merge_points([], parse_points(json.dumps(POINTS))["points"])
    merge_points(points, [{**parse_points(json.dumps(POINTS))["points"][0], "keyPoints": ["新的要点"]}])
    assert len(points) == 3
    assert "新的要点" in points[0]["keyPoints"]
    resolve_title_links(points)
    ids = {p["title"]: p["id"] for p in points}
    assert points[1]["prerequisites"] == [ids["均值与方差"]]
    assert points[0]["related"] == [ids["标准化"]]


def test_chunk_material_splits_prose_on_headings():
    text = "\n".join(f"## 第{i}节\n" + "内容。" * 400 for i in range(6))
    chunks = chunk_material(text, target=2000)
    assert len(chunks) > 1
    assert sum(chunk.count("## 第") for chunk in chunks) == 6


def test_material_job_builds_knowledge_graph_and_linked_questions(tmp_path):
    async def run():
        seen = []
        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(deepseek_handler(seen)))
        service.save_settings(AiSettingsInput(apiKey="mock-test-key"))
        job = await service.create_job("notes.md", "# 数据预处理\n归一化与标准化。", "material", {"perPoint": 1})
        await service.tasks[job["id"]]
        done = service.get_job(job["id"])
        assert done["status"] == "complete", done["error"]
        knowledge = done["result"]["knowledge"]
        ids = {p["title"]: p["id"] for p in knowledge}
        # The link pass adds k3 -> k1 as a prerequisite and drops the invented k9 edge.
        assert ids["均值与方差"] in next(p for p in knowledge if p["title"] == "归一化")["prerequisites"]
        questions = done["result"]["questions"]
        assert len(questions) == 3
        assert {q["knowledgeIds"][0] for q in questions} == set(ids.values())
        assert not any("AI 生成" in w for q in questions for w in q["warnings"])
        assert seen == [KNOWLEDGE_PROMPT, LINK_PROMPT, QUESTION_PROMPT]
    asyncio.run(run())


def test_material_generation_accepts_vocabulary_with_original_knowledge_links():
    point = {'id': 'vocab_point', 'title': 'discover', 'summary': 'discover 意为发现', 'keyPoints': [], 'importance': 2}

    async def chat(system, parts, instruction, parse):
        assert system == QUESTION_PROMPT and '题型从 vocabulary 中选择' in instruction
        return parse(json.dumps({'questions': [
            {'type': 'vocabulary', 'stem': 'Translate “发现”.', 'answer': 'discover',
             'blankAnswers': [['discover']], 'knowledgeIds': ['k1']},
        ], 'hasMore': False}))

    questions, warnings = asyncio.run(generate_questions(chat, [point], 1, ['vocabulary'], lambda **_: None))
    result, = questions
    assert warnings == []
    assert result['answerSource'] == 'ai'
    assert result['blankAnswers'] == [['discover']]
    assert result['knowledgeIds'] == ['vocab_point']


@pytest.mark.parametrize("search_status", [200, 429])
def test_material_search_imports_web_exercises_and_fills_gaps_from_notes(tmp_path, search_status):
    async def run():
        queries = []
        stem = "归一化后的区间是什么？"
        private_text = "这段上传资料的原文不会作为搜索词。"
        web_item = {
            "type": "choice", "stem": stem, "options": ["A. [-1,1]", "B. [0,1]"], "answer": "B",
            "answerEvidence": "参考答案：B", "sourceIndex": 1, "knowledgeIds": ["k1"],
        }
        generated = {
            "type": "choice", "stem": "标准化使用哪些统计量？", "options": ["A. 均值和标准差", "B. 中位数和极差"],
            "answer": "A", "knowledgeIds": ["k2"],
        }

        def handler(request):
            payload = json.loads(request.content)
            if request.url.path == "/v1/tools/search":
                assert payload["count"] == 3 and payload["need_content"] is True
                assert private_text not in payload["query"]
                queries.append(payload["query"])
                if search_status == 429:
                    return httpx.Response(429, json={"error": {"message": "rate limited"}})
                return httpx.Response(200, json={"results": [{
                    "title": "数据预处理练习", "url": "https://example.org/scaling",
                    "content": f"{stem}\nA. [-1,1]\nB. [0,1]\n参考答案：B",
                }]})
            system = payload["messages"][0]["content"]
            if system == EXERCISE_PROMPT:
                data = json.loads(payload["messages"][1]["content"][0]["text"])
                assert len(data["pages"]) == 1
                assert "url" not in data["pages"][0]
                content = {"questions": [web_item], "hasMore": False}
            elif system == QUESTION_PROMPT:
                items = [web_item, generated] if search_status == 200 else [generated]
                content = {"questions": items, "hasMore": False}
            else:
                content = reply(system, "")
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})

        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey="mock-test-key"))
        job = await service.create_job("数据预处理.txt", private_text, "material",
                                       {"types": ["choice"], "perPoint": 1, "search": True})
        await service.tasks[job["id"]]
        done = service.get_job(job["id"])
        assert done["status"] == "complete", done["error"]
        result = done["result"]
        assert len(queries) == 2 and all("练习题" in query for query in queries)
        assert [q["stem"] for q in result["questions"]] == ([stem, generated["stem"]] if search_status == 200 else [generated["stem"]])
        assert "reference" not in result["questions"][-1]
        if search_status == 200:
            extracted = result["questions"][0]
            assert extracted["reference"] == {"title": "数据预处理练习", "url": "https://example.org/scaling"}
            assert extracted["answerSource"] == "source"
            assert extracted["knowledgeIds"] == [result["knowledge"][0]["id"]]
            assert "收录了 1 道" in result["importWarnings"][0]
        else:
            assert any("未完成" in warning for warning in result["importWarnings"])

    asyncio.run(run())


def test_cet_writing_rejects_chinese_compositions_and_unrelated_english_prompts(tmp_path):
    async def run():
        original_stems = [
            "请以《这里真美》为题写一篇文章。字数400字左右。",
            "Write an English essay about online advertising.",
            "请用英语写一篇短文，向外国游客介绍 Taihu Lake。",
        ]
        web_items = [
            {"type": "writing", "stem": stem, "answer": "", "answerLanguage": "en",
             "sourceIndex": index, "knowledgeIds": ["k1"]}
            for index, stem in enumerate(original_stems, 1)
        ]
        generated = [
            {"type": "writing", "stem": "请用中文介绍太湖。", "answer": "太湖风景秀丽，值得一游。", "knowledgeIds": ["k1"]},
            {"type": "writing", "stem": "请写一篇约100词的英语短文，向外国朋友介绍太湖。",
             "answer": "Taihu Lake is known for its unique scenery. Its wide waters and quiet shores offer visitors a clear view of its natural beauty.",
             "knowledgeIds": ["k1"]},
        ]
        queries = []

        def handler(request):
            request_data = json.loads(request.content)
            if request.url.path == "/v1/tools/search":
                query = request_data["query"]
                queries.append(query)
                assert "English writing prompt" in query
                return httpx.Response(200, json={"results": [
                    {"title": f"Writing task {i}", "url": f"https://example.org/{i}", "content": stem}
                    for i, stem in enumerate(original_stems, 1)
                ]})
            system = request_data["messages"][0]["content"]
            user = request_data["messages"][1]["content"]
            if system == KNOWLEDGE_PROMPT:
                content = {"points": [{
                    "title": "自然景观表达", "summary": "自然风光用 natural beauty，太湖译为 Taihu Lake。",
                    "keyPoints": ["风景独特：unique scenery", "太湖：Taihu Lake"], "terms": ["Taihu Lake", "unique scenery"],
                    "importance": 3,
                }], "hasMore": False}
            elif system == EXERCISE_PROMPT:
                assert json.loads(user[0]["text"])["points"][0]["writingLanguage"] == "en"
                content = {"questions": web_items, "hasMore": False}
            else:
                assert system == QUESTION_PROMPT
                assert any("写作题须要求用英语作答" in part["text"] for part in user)
                content = {"questions": generated, "hasMore": False}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})

        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey="mock-test-key"))
        job = await service.create_job("四六级翻译特色词汇.txt", "这是一份中文讲解的资料。太湖是中国的自然景观。",
                                       "material", {"types": ["writing"], "search": True, "perPoint": 1})
        await service.tasks[job["id"]]
        done = service.get_job(job["id"])
        assert done["status"] == "complete", done["error"]
        mined, local = done["result"]["questions"]
        assert mined["reference"]["url"] == "https://example.org/3"
        assert mined["answerLanguage"] == local["answerLanguage"] == "en"
        assert local["stem"] == generated[1]["stem"]
        assert queries == ["Taihu Lake English writing prompt"]

    asyncio.run(run())


def test_writing_language_respects_chinese_material_and_english_notes():
    from server.study_agent import source_writing_language, valid_writing

    assert source_writing_language("Notes", "These descriptions show how authors organize paragraphs around a central theme.") == "en"
    assert source_writing_language("语文作文练习", "This introductory page is written in English.") == "zh"
    point = {"title": "家乡风景", "summary": "用准确的细节描述家乡风景。"}
    question = {"type": "writing", "stem": "Write a paragraph in Chinese about your 家乡风景。", "answer": ""}
    assert valid_writing(question, [point], "zh", sourced=True)
    assert question["answerLanguage"] == "zh"


def test_material_import_preserves_selected_questions_when_other_rows_are_invalid(tmp_path):
    async def run():
        def handler(request):
            payload = json.loads(request.content)
            system = payload['messages'][0]['content']
            item = {'stem': 'Translate: I agree.', 'answer': '我同意。', 'knowledgeIds': ['k1']}
            if system == QUESTION_PROMPT:
                choice = {'type': 'choice', 'stem': 'Tim goes by bus. How does Tim go?',
                          'options': ['A. By bus', 'B. By train'], 'knowledgeIds': ['k1']}
                content = {'questions': [
                    {**item, 'type': 'translation'},
                    {**item, 'type': 'short'},
                    {**item, 'type': 'listening'},
                    {**item, 'type': 'translation', 'knowledgeIds': ['missing']},
                    {**item, 'type': 'translation', 'stem': ''},
                    {**choice, 'answer': 'D'},
                    {**choice, 'answer': 'A'},
                    {**choice, 'type': 'reading', 'stem': '大学英语四级写作主要分为哪两大核心类别？',
                     'options': ['A. 议论文和应用文', 'B. 记叙文和说明文'], 'answer': 'A'},
                ], 'hasMore': False}
            else:
                content = reply(system, '')
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(content)}}]})

        service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey='mock-test-key'))
        job = await service.create_job('答题技巧.txt', 'Translate words in context.', 'material',
                                       {'types': ['translation', 'choice', 'reading']})
        await service.tasks[job['id']]
        done = service.get_job(job['id'])
        assert done['status'] == 'complete', done['error']
        result = done['result']
        assert [q['type'] for q in result['questions']] == ['translation', 'choice']
        assert len(result['knowledge']) == 3
        assert '跳过 6 道' in result['importWarnings'][0]
    asyncio.run(run())


def test_reading_only_without_a_passage_keeps_knowledge_and_does_not_generate_generic_items(tmp_path):
    async def run():
        seen = []
        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(deepseek_handler(seen)))
        service.save_settings(AiSettingsInput(apiKey="mock-test-key"))
        notes = "议论文模板：[topic] 某话题。主题词：joint efforts。"
        job = await service.create_job("四级写作模板.txt", notes, "material", {"types": ["reading"]})
        await service.tasks[job["id"]]
        done = service.get_job(job["id"])
        assert done["status"] == "complete", done["error"]
        assert done["result"]["questions"] == []
        assert done["result"]["knowledge"]
        assert any("阅读" in warning for warning in done["result"]["importWarnings"])
        assert seen == [KNOWLEDGE_PROMPT, LINK_PROMPT]

    asyncio.run(run())


def test_material_import_finds_and_reviews_a_reading_passage_automatically(tmp_path):
    from server.reading_material import READING_QUESTIONS_PROMPT, READING_VERIFY_PROMPT

    async def run():
        seen = []
        first = (
            "The residents of Maple Street wanted to grow fresh vegetables but few of them had space at home. "
            "The council offered to lend them an empty lot near the bus station, which they turned into a community garden. "
            "Rather than dividing the space into private plots, the group decided to share tools, plants, and responsibility for the entire site."
        )
        second = (
            "At first, organizers worried that asking volunteers to work together would make it difficult to find enough people. "
            "They started offering short shifts and invited families to harvest vegetables after each session. "
            "Within two months, almost every weekend shift was filled, and a local teacher began bringing pupils to observe how food grows."
        )
        passage = f"{first}\n\n{second}"
        evidence = "They started offering short shifts and invited families to harvest vegetables after each session."

        def handler(request):
            payload = json.loads(request.content)
            if request.url.path == "/v1/tools/search":
                assert "community garden" in payload["query"]
                return httpx.Response(200, json={"results": [{
                    "title": "The Maple Street Garden", "url": "https://example.edu/garden", "content": passage,
                }]})

            system = payload["messages"][0]["content"]
            seen.append(system)
            if system == KNOWLEDGE_PROMPT:
                value = {"points": [{
                    "title": "社区菜园", "summary": "community garden 指社区共同管理的菜园。", "terms": ["community garden"],
                }], "hasMore": False}
            elif system == READING_QUESTIONS_PROMPT:
                value = {"passages": [{"sourceIndex": 1, "passageLines": [1, 2], "questions": [{
                    "stem": "How did the organizers make volunteering easier for families?",
                    "options": [{"label": label, "text": text} for label, text in [
                        ("A", "They offered short shifts."), ("B", "They assigned each family a private plot."),
                        ("C", "They paid all the volunteers."), ("D", "They opened a second site."),
                    ]], "answer": "A", "knowledgeIds": ["k1"], "evidence": evidence,
                }]}], "hasMore": False}
            elif system == READING_VERIFY_PROMPT:
                data = json.loads(payload["messages"][1]["content"][0]["text"])
                assert data["passages"][0]["text"] == passage
                value = {"approved": [{"id": 1, "choice": "A"}]}
            else:
                raise AssertionError("Reading-only uploads should bypass generic question generation")
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}}]})

        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey="mock-test-key"))
        job = await service.create_job("四级词汇.txt", "community garden 社区菜园", "material",
                                       {"types": ["reading"], "search": True})
        await service.tasks[job["id"]]
        done = service.get_job(job["id"])
        assert done["status"] == "complete", done["error"]
        article_question, = done["result"]["questions"]
        assert article_question["passage"] == passage and article_question["readingEvidence"] == evidence
        assert article_question["reference"]["url"] == "https://example.edu/garden"
        assert article_question["knowledgeIds"] == [done["result"]["knowledge"][0]["id"]]
        assert seen == [KNOWLEDGE_PROMPT, READING_QUESTIONS_PROMPT, READING_VERIFY_PROMPT]

    asyncio.run(run())


@pytest.mark.parametrize("generator", ["api", "ollama"])
def test_material_import_saves_notes_when_question_generation_cannot_be_repaired(tmp_path, generator):
    async def run():
        question_requests = 0

        def handler(request):
            nonlocal question_requests
            payload = json.loads(request.content)
            system = payload['messages'][0]['content']
            if system == QUESTION_PROMPT:
                question_requests += 1
                if generator == "ollama":
                    return httpx.Response(500, json={"error": "prediction aborted, token repeat limit reached"})
                content = {'questions': [{'type': 'listening', 'stem': '听录音选出答案。', 'answer': 'B', 'knowledgeIds': ['k1']}], 'hasMore': False}
            else:
                content = reply(system, '')
            message = {"content": json.dumps(content)}
            response = {"message": message} if generator == "ollama" else {"choices": [{"message": message}]}
            return httpx.Response(200, json=response)

        service = AiImportService(tmp_path / 'ai.sqlite', transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey='' if generator == 'ollama' else 'mock-test-key', generator=generator))
        job = await service.create_job('听力技巧.txt', '听前预读选项。', 'material', {'types': ['writing']})
        await service.tasks[job['id']]
        done = service.get_job(job['id'])
        assert done['status'] == 'complete', done['error']
        assert question_requests == 2
        assert done['result']['questions'] == []
        assert len(done['result']['knowledge']) == 3
        assert '已保留知识点' in done['result']['importWarnings'][0]
    asyncio.run(run())


def test_local_generator_needs_no_api_key_and_calls_ollama(tmp_path):
    async def run():
        paths = []

        def handler(request):
            payload = json.loads(request.content)
            paths.append(request.url.path)
            assert payload["format"] == "json" and payload["think"] is False
            content = json.dumps(reply(payload["messages"][0]["content"], payload["messages"][1]["content"]), ensure_ascii=False)
            return httpx.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey="", generator="ollama"))
        job = await service.create_job("notes.txt", "归一化", "material")
        await service.tasks[job["id"]]
        assert service.get_job(job["id"])["status"] == "complete"
        assert set(paths) == {"/api/chat"}
        image = await service.create_job("page.png", b"png", "material")
        await service.tasks[image["id"]]
        assert "云端 API" in service.get_job(image["id"])["error"]
    asyncio.run(run())


def test_knowledge_mode_maps_existing_questions(tmp_path):
    async def run():
        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(deepseek_handler([])))
        service.save_settings(AiSettingsInput(apiKey="mock-test-key"))
        questions = [{"id": "real_a", "stem": "归一化区间？", "answer": "[0,1]"}, {"id": "real_b", "stem": "异常值影响？", "answer": "敏感"}]
        job = await service.create_job("题库", questions, "knowledge")
        await service.tasks[job["id"]]
        result = service.get_job(job["id"])["result"]
        point_id = result["knowledge"][0]["id"]
        assert result["questionLinks"] == {"real_a": [point_id], "real_b": [point_id]}
    asyncio.run(run())


def test_hint_redacts_answers_but_completion_keeps_text():
    data = AssistInput(mode="hint", type="blank", stem="缩放区间是____", reference="[0,1]", accepted=[["零到一", "[0,1]"]])
    assert "零到一" not in clean_output("提示：答案是零到一", data)
    assert "▢" in redact("就是 [0,1] 吧", secrets_for(data))
    short = AssistInput(mode="complete", type="short", stem="?", reference="对异常值敏感，因为依赖最大最小值", userAnswer="归一化")
    assert clean_output("归一化对异常值敏感\n多余", short) == "对异常值敏感"
    assert clean_output("对异常值更敏感；标准化受影响较小。", short) == "对异常值更敏感；"
    spaced = AssistInput(mode="hint", type="blank", stem="?", reference="[0,1]", accepted=[["0到1"]], level=3)
    assert "0 到 1" not in clean_output("数据被压缩到 0 到 1 之间", spaced)


def test_assist_status_reports_unavailable_ollama(tmp_path, monkeypatch):
    import server.answer_assist as assist
    from server.settings_store import SettingsStore

    store = SettingsStore(tmp_path / "settings.sqlite")
    store.save({"assistProvider": "ollama", "ollamaUrl": "http://127.0.0.1:9", "apiKey": ""})
    monkeypatch.setattr(assist, "default_store", lambda: store)
    with TestClient(app) as client:
        body = client.get("/api/assist/status").json()
    assert body["available"] is False and body["provider"] == "ollama" and body["reason"] == "ollama-down"


def test_small_model_shapes_are_coerced_not_rejected():
    from server.ai_import import normalize_batch
    raw = json.dumps({"questions": [
        {"type": "choice", "stem": "归一化区间？", "options": ["A. [0,1]", "B、[-1,1]", "C) 任意"], "answer": ["A"], "answerSource": "ai"},
        {"type": "true_false", "stem": "归一化对异常值敏感。", "options": ["√", "×"], "answer": "正确", "answerSource": "ai"},
        {"type": "blank", "stem": "分成____份，对异常值____。", "options": None, "answer": ["k", "敏感"], "blankAnswers": ["k", "敏感"], "answerSource": "ai"},
    ], "hasMore": False}, ensure_ascii=False)
    choice, judge, blank = normalize_batch(raw, generated=True)["questions"]
    assert [o["label"] for o in choice["options"]] == ["A", "B", "C"] and choice["options"][1]["text"] == "[-1,1]"
    assert judge["answer"] == "√" and judge["options"] == []
    assert blank["blankAnswers"] == [["k"], ["敏感"]] and blank["answer"] == "k；敏感"
