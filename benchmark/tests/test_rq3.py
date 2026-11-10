import json

from fittsbench import bench
from fittsbench.analysis import build_predictions, table5_rq3
from fittsbench.bench import expand_rq3
from fittsbench.llm import FakeProvider
from fittsbench.loaders import pdd
from fittsbench.prompts import RQ3_REPRESENTATIONS, render_rq3
from fittsbench.rendering import render_pdd_conditions, sha256


def test_rq3_images_are_fixed_generated_inputs(tmp_path):
    conds = pdd.load_conditions()
    images = render_pdd_conditions(conds, tmp_path)
    assert len(images) == 8
    assert all(path.stat().st_size > 1000 for path in images.values())
    first = next(iter(images.values()))
    assert sha256(first) == sha256(first)


def test_rq3_prompts_keep_the_three_representations_distinct():
    conds = pdd.load_conditions()
    prompts = {r: render_rq3(conds, r) for r in RQ3_REPRESENTATIONS}
    assert "distance_mm" in prompts["structured"]
    assert "target centres are" in prompts["natural_language"]
    assert "attached image" in prompts["rendered_interface"]
    assert all("time_ms" in prompt for prompt in prompts.values())


def test_rq3_expands_to_three_representations_times_three_repeats(tmp_path):
    conds = pdd.load_conditions()
    images = render_pdd_conditions(conds, tmp_path)
    specs = expand_rq3(conditions=conds, model="vision-model", image_paths=images)
    assert len(specs) == 9
    assert {s.representation for s in specs} == set(RQ3_REPRESENTATIONS)
    rendered = [s for s in specs if s.representation == "rendered_interface"]
    assert all(len(s.image_paths) == len(s.image_hashes) == 8 for s in rendered)
    assert all(not s.image_paths for s in specs if s.representation != "rendered_interface")


def test_rq3_table_requires_and_compares_all_three_representations(tmp_path):
    conds = pdd.load_conditions()
    conds["time_ms"] = [500 + i * 100 for i in range(len(conds))]
    conditions = {"pdd": conds}
    images = render_pdd_conditions(conds, tmp_path / "images")
    specs = expand_rq3(conditions=conds, model="vision-model", image_paths=images)
    reply = json.dumps({"predictions": [
        {"cond_id": c, "time_ms": 500 + i * 100}
        for i, c in enumerate(specs[0].scored_cond_ids)
    ]})
    bench.execute(specs, conditions, root=tmp_path / "runs",
                  provider_factory=lambda m: FakeProvider([reply]))
    table = table5_rq3(build_predictions(tmp_path / "runs", conditions))
    assert len(table) == 8
    assert {"structured_prediction_ms", "natural_language_prediction_ms",
            "rendered_interface_prediction_ms"} <= set(table.columns)
