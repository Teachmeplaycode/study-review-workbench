import asyncio
import json

from server.reading_material import MAX_SOURCES, READING_VERIFY_PROMPT, build_reading_questions, reading_queries


PASSAGE = """The public library in Northfield wanted to help people who could not reach the town centre after work. In the past, its members had to borrow and return books at one building. The staff talked to people at bus stops and collected feedback from families, students, and local employers. They found that a later closing time would help some visitors, but it would not make the journey shorter for those living outside the town.

After several meetings, the library created a mobile service instead of extending its evening opening hours. A small van now visits different neighbourhoods on a weekly schedule. Members can reserve books online and collect them at a regular stop. Another benefit is that people can ask staff for recommendations without travelling across town. Although the van carries fewer books than the main library, it has made the service easier to use for many residents."""
EVIDENCE = "the library created a mobile service instead of extending its evening opening hours"
POINTS = [
    {"id": "p1", "title": "instead of 表达替代", "terms": ["instead of", "mobile service"], "summary": "阅读决策语境。", "importance": 3},
    {"id": "p2", "title": "public library", "terms": ["local residents", "borrow books"], "importance": 2},
]


def question(**overrides):
    return {"stem": "How did the library respond to the feedback?", "options": [
        {"label": "A", "text": "It launched a mobile service."},
        {"label": "B", "text": "It extended the evening opening hours."},
        {"label": "C", "text": "It set up an extra town centre branch."},
        {"label": "D", "text": "It limited requests to employers."},
    ], "answer": "A", "evidence": EVIDENCE, "knowledgeIds": ["k1", "unknown"], **overrides}


def configured_chat(*, rows=None, indices=None):
    async def chat(system, parts, instruction, parse):
        data = json.loads(parts[0]["text"])
        if system == READING_VERIFY_PROMPT:
            approved = [{"id": item["id"], "choice": "A" if item["options"] else None}
                        for group in data["passages"] for item in group["questions"]]
            return parse(json.dumps({"approved": approved}))
        assert "真实英文语篇" in system
        assert data["points"][0]["id"] == "k1" and data["points"][0]["terms"] == POINTS[0]["terms"]
        page = data["pages"][0]
        return parse(json.dumps({"passages": [{"sourceIndex": page["sourceIndex"],
                                               "passageLines": indices or [1, 2],
                                               "questions": rows if rows is not None else [question()]}], "hasMore": False}))
    return chat


def test_reading_uses_original_article_verbatim_without_exposing_model_url():
    async def search(_query):
        return [{"title": "Northfield Library Service", "url": "https://example.edu/library", "content": PASSAGE}]

    rows = [question(url="https://forged.test", passage="model text")]
    questions, warnings = asyncio.run(build_reading_questions(configured_chat(rows=rows), search, POINTS, topic="CET-4 Vocabulary"))
    result, = questions
    assert result["passage"] == PASSAGE and result["stem"] == rows[0]["stem"]
    assert result["answerSource"] == "ai" and result["answer"] == "A"
    assert result["knowledgeIds"] == ["p1"] and result["readingEvidence"] == EVIDENCE
    assert result["reference"] == {"title": "Northfield Library Service", "url": "https://example.edu/library"}
    assert not warnings


def test_plaintext_passage_outranks_search_and_remains_verbatim_without_url():
    async def search(_query):
        raise AssertionError("Search should not run when uploaded article is usable")

    body = f"## 阅读理解\n\n{PASSAGE}\n\nAnswer: A"
    rows = [question(), question(stem="How can readers collect the books they reserve?", options=[],
                                 answer="They can collect them at a regular van stop.",
                                 evidence="Members can reserve books online and collect them at a regular stop")]
    questions, warnings = asyncio.run(build_reading_questions(configured_chat(indices=[2, 3], rows=rows), search, POINTS, provided_text=body))
    assert len(questions) == 2 and not warnings
    assert all(result["passage"] == PASSAGE and "reference" not in result for result in questions)


def test_short_snippets_and_placeholders_never_become_reading():
    calls = []

    async def search(query):
        calls.append(query)
        return [{"title": "短摘要", "url": "https://example.edu/snippet", "content": "", "summary": PASSAGE},
                {"title": "短片段", "url": "https://example.edu/tiny", "content": "The library has a book."}]

    result, warnings = asyncio.run(build_reading_questions(configured_chat(), search, POINTS, topic="大学英语四级", provided_text="[insert reading here]"))
    assert result == [] and warnings and 1 < len(calls) <= 3
    assert "CET-4" in calls[0] and "instead of" in calls[0]
    assert "local residents" in calls[1] and reading_queries(POINTS, "大学英语四级") == calls


def test_disallows_fabricated_evidence_and_unknown_point_ids():
    async def search(_query):
        return [{"title": "Northfield Library Service", "url": "https://example.edu/library", "content": PASSAGE}]

    rows = [question(evidence="the library chose to open until midnight"), question(knowledgeIds=["invented"])]
    result, warnings = asyncio.run(build_reading_questions(configured_chat(rows=rows), search, POINTS))
    assert result == [] and warnings


def test_verifier_rejects_standalone_vocabulary_and_disagrees_with_wrong_key():
    rows = [
        question(),
        question(stem="What does the expression instead of mean?", options=[
            {"label": "A", "text": "In place of"},
            {"label": "B", "text": "Together with"},
            {"label": "C", "text": "Because of"},
            {"label": "D", "text": "As soon as"},
        ]),
        question(stem="What did the library do after the meetings?", answer="B"),
    ]

    async def chat(system, parts, instruction, parse):
        if system != READING_VERIFY_PROMPT:
            return await configured_chat(rows=rows)(system, parts, instruction, parse)
        group, = json.loads(parts[0]["text"])["passages"]
        assert group["text"] == PASSAGE
        assert [item["id"] for item in group["questions"]] == [1, 2, 3]
        assert all("answer" not in item and "referenceAnswer" not in item for item in group["questions"])
        return parse(json.dumps({"approved": [
            {"id": 1, "choice": "A", "passage": "Unverified replacement"},
            {"id": 3, "choice": "A"},
            {"id": 400, "choice": "A"},
        ]}))

    result, warnings = asyncio.run(build_reading_questions(chat, None, POINTS, provided_text=PASSAGE))
    accepted, = result
    assert accepted["stem"] == rows[0]["stem"] and accepted["passage"] == PASSAGE and not warnings


def test_search_continues_when_verifier_rejects_passage():
    calls, reviewed = [], []

    async def search(query):
        calls.append(query)
        return [{"title": "Library article", "url": f"https://example.edu/library/{len(calls)}", "content": PASSAGE}]

    async def chat(system, parts, instruction, parse):
        if system == READING_VERIFY_PROMPT:
            reviewed.append(json.loads(parts[0]["text"]))
            if len(reviewed) == 1:
                return parse('{"approved":[]}')
        return await configured_chat()(system, parts, instruction, parse)

    result, warnings = asyncio.run(build_reading_questions(chat, search, POINTS))
    assert len(calls) == len(reviewed) == 2
    assert result[0]["reference"]["url"] == "https://example.edu/library/2" and not warnings


def test_verifier_response_failure_does_not_publish_candidates():
    async def chat(system, parts, instruction, parse):
        if system == READING_VERIFY_PROMPT:
            return parse('{"approved":null}')
        return await configured_chat()(system, parts, instruction, parse)

    result, warnings = asyncio.run(build_reading_questions(chat, None, POINTS, provided_text=PASSAGE))
    assert result == [] and warnings


def test_new_lookup_is_verified_after_full_invalid_candidate_group():
    lookups, candidate_groups = [], []
    misleading_passage = PASSAGE.replace(EVIDENCE, "the librarians changed when visitors could collect reservations")

    async def search(query):
        lookups.append(query)
        if len(lookups) == 1:
            return [{"title": "Unrelated library article", "url": f"https://example.edu/article/{i}",
                     "content": misleading_passage} for i in range(MAX_SOURCES)]
        return [{"title": "Northfield Library Service", "url": "https://example.edu/library", "content": PASSAGE}]

    async def chat(system, parts, instruction, parse):
        if system != READING_VERIFY_PROMPT:
            candidate_groups.append(json.loads(parts[0]["text"])["pages"])
        return await configured_chat()(system, parts, instruction, parse)

    result, warnings = asyncio.run(build_reading_questions(chat, search, POINTS, topic="CET-4 Vocabulary"))
    assert len(lookups) == 2
    assert [len(group) for group in candidate_groups] == [MAX_SOURCES, 1]
    assert result[0]["passage"] == PASSAGE and result[0]["reference"]["url"] == "https://example.edu/library"
    assert not warnings


def test_reaches_deeper_articles_without_accepting_a_cutoff():
    # Chinese navigation fills the first search window, while the passage starts farther down.
    navigation = ("查找资料 馆藏信息 借阅规则 网站首页 " * 180).strip()
    content = f"{navigation}\n\n{PASSAGE}"

    async def search(_query):
        return [{"title": "Northfield Library Service", "url": "https://example.edu/library", "content": content}]

    result, warnings = asyncio.run(build_reading_questions(configured_chat(), search, POINTS))
    assert not warnings and result[0]["passage"] == PASSAGE
    # A 100+ word span still needs to end at a real sentence boundary.
    result, warnings = asyncio.run(build_reading_questions(configured_chat(), None, POINTS, provided_text=PASSAGE.rstrip(".")))
    assert result == [] and warnings


def test_rejects_long_templates_and_chinese_dominant_instructions():
    for body in (PASSAGE.replace("Northfield", "[name]"), f"{'词汇练习说明' * 100}\n\n{PASSAGE}"):
        result, warnings = asyncio.run(build_reading_questions(configured_chat(indices=[1, len(body.splitlines()) - 1]), None,
                                                                POINTS, provided_text=body))
        assert result == [] and warnings


def test_queries_never_exceed_search_api_limit():
    terms = ["joint efforts", "address problems", "cannot be achieved overnight", "international collaborative engagement initiatives"]
    queries = reading_queries([{"title": "四级练习" * 40, "terms": terms}], "四级专题" * 30)
    assert queries and all(len(query) <= 128 for query in queries)
    assert queries[0].startswith('"joint efforts" CET-4')
    assert "cannot be achieved overnight" in queries[1] and "site:learningenglish.voanews.com" in queries[1]
    assert "address problems" in queries[2] and "site:learnenglish.britishcouncil.org" in queries[2]
