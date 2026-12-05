from . import local_model_catalog as catalog


def picks(memory, disk):
    rows = catalog.recommended_models({"memoryBytes": memory, "freeDiskBytes": disk})
    return {role: row["model"] for row in rows for role in row["recommendedFor"]}


def test_apple_silicon_24_gib_picks_small_models_for_each_role():
    selection = picks(24 * catalog.GIB, 30 * catalog.GIB)
    assert selection == {
        "visionReviewer": "qwen3.5:9b",
        "generator": "qwen3.5:9b",
        "codeReviewer": "qwen3.5:9b",
        "assistProvider": "qwen3.5:9b",
        "typeReviewProvider": "qwen3.5:9b",
        "completionProvider": "qwen2.5-coder:1.5b-base",
    }


def test_light_hardware_and_limited_disk_choose_smaller_models():
    small = picks(8 * catalog.GIB, 20 * catalog.GIB)
    assert small["generator"] == "qwen3.5:2b"
    assert small["visionReviewer"] == "qwen3.5:2b"
    assert picks(8 * catalog.GIB, 3_300_000_000)["visionReviewer"] == "qwen3-vl:2b-instruct"
    assert picks(24 * catalog.GIB, 1_650_000_000) == {"completionProvider": "qwen2.5-coder:0.5b-base"}
    assert not picks(None, 100 * catalog.GIB)


def test_local_machine_reports_capacity_and_passes_unknown_disk_state(monkeypatch):
    monkeypatch.setattr(catalog.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(catalog.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(catalog.os, "sysconf", {"SC_PHYS_PAGES": 1_572_864, "SC_PAGE_SIZE": 16_384}.__getitem__)
    monkeypatch.setattr(catalog, "_model_disk_space", lambda: None)

    machine = catalog.local_machine()
    assert machine == {"platform": "macos", "arch": "arm64", "memoryBytes": 24 * catalog.GIB,
                       "freeDiskBytes": None, "profile": "balanced"}
    rows = {row["model"]: row for row in catalog.recommended_models(machine)}
    assert rows["qwen3.5:9b"]["fits"] is None
    assert rows["qwen3.5:27b"]["fits"] is False
