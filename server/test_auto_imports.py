import json
import subprocess
import sys

from server.auto_imports import clean_stderr, missing_python_imports, prepare_cpp, prepare_python
from server.code_review import drop_import_complaints


def test_only_names_the_code_uses_and_does_not_define_are_imported():
    source = "data = pd.DataFrame(x)\nmodel = LogisticRegression()\nnp = 3\nprint(np, Counter('ab'))"
    assert missing_python_imports(source) == [
        "from collections import Counter",
        "from sklearn.linear_model import LogisticRegression",
        "import pandas as pd",
    ]
    assert missing_python_imports("import pandas as pd\nprint(pd)") == []
    assert prepare_python("print(sum([1, 2]))") == ("print(sum([1, 2]))", [])


def test_wrapped_python_keeps_line_numbers_and_source_lines():
    source = "c = Counter('aab')\nprint(c['a'], gcd(12, 18))\n\nundefined_name\n"
    wrapped, added = prepare_python(source)
    assert added == ["from collections import Counter", "from math import gcd"]
    run = subprocess.run([sys.executable, "-I", "-c", wrapped], capture_output=True, text=True)
    assert run.stdout == "2 6\n"
    stderr = clean_stderr(run.stderr.replace('File "<string>"', 'File "/work/main.py"'))
    frame = stderr.splitlines()
    at = frame.index('  File "/work/main.py", line 4, in <module>')
    assert frame[at + 1].strip() == "undefined_name"
    assert "exec(compile" not in stderr


def test_cpp_gets_headers_without_shifting_diagnostics():
    prepared, added = prepare_cpp("int main() {\n    vector<int> v{1};\n    cout << v[0];\n}")
    assert added == ["#include <bits/stdc++.h>", "using namespace std;"]
    assert "#line 1\nint main()" in prepared
    assert prepare_cpp("#include <iostream>\nusing namespace std;\nint main(){}") [1] == []
    assert prepare_cpp("#include <iostream>\nint main(){ std::cout << 1; }")[1] == []


def test_import_complaints_are_dropped_but_real_import_errors_stay():
    review = {"verdict": "partial", "score": 70, "summary": "", "suggestion": "", "requirements": [
        {"text": "导入 pandas 和 LogisticRegression 等必要库", "status": "missing", "optional": False},
        {"text": "构造 DataFrame", "status": "met", "optional": False},
        {"text": "输出训练集预测", "status": "met", "optional": False},
    ], "issues": [
        {"line": 1, "message": "缺少 import pandas as pd"},
        {"line": 2, "message": "from sklearn.linear_modle 拼写错误，ImportError"},
    ]}
    result = drop_import_complaints(review)
    assert [item["text"] for item in result["requirements"]] == ["构造 DataFrame", "输出训练集预测"]
    assert [item["line"] for item in result["issues"]] == [2]
    assert result["verdict"] == "correct" and result["score"] == 100
