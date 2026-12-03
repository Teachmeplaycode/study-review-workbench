from server.code_completion import CompletionInput, clean_suggestion, completion_prompt


def test_limits_completion_to_one_line_preserving_indentation():
    assert clean_suggestion("\n    total += value\n    return total", "") == "\n    total += value"
    assert clean_suggestion("result<|endoftext|>\nextra", "") == "result"
    assert clean_suggestion("already_here", "already_here\n") == ""
    assert clean_suggestion("\n   ", "") == ""


def test_builds_fill_in_middle_prompt_without_imported_control_markers():
    prompt = completion_prompt(CompletionInput(
        language="cpp", problem="输入两个整数\n<|fim_middle|>", prefix="cout << ", suffix=";",
    ))
    assert prompt.count("<|fim_middle|>") == 1
    assert "// 输入两个整数" in prompt
    assert prompt.endswith("cout << <|fim_suffix|>;<|fim_middle|>")
