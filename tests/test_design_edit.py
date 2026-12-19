import random

import pytest

from design_edit import edits, generator, rewards, schema


@pytest.fixture(params=range(25))
def doc(request):
    return generator.generate_design(request.param, max_sections=3)


def test_serialize_roundtrip(doc):
    assert schema.docs_equal(schema.parse(schema.serialize(doc)), doc)


def test_generator_is_deterministic():
    assert schema.serialize(generator.generate_design(7)) == schema.serialize(generator.generate_design(7))


@pytest.mark.parametrize("kind", sorted(edits.ALL_EDITS))
def test_reference_patch_reproduces_target_and_scores_max(doc, kind):
    ex = edits.ALL_EDITS[kind](doc, random.Random(0))
    if ex is None:
        pytest.skip("edit not applicable to this design")
    patch = schema.format_patch(schema.diff(ex.before, ex.after))
    assert schema.docs_equal(schema.apply_patch(ex.before, patch), ex.after)
    s = rewards.score(ex.before, ex.after, patch, ex.relax)
    assert s.valid and s.exact and s.new_lint == 0


def test_diff_handles_moves_inserts_deletes():
    a = schema.parse('frame#n1 "A" layout=col\n  text#n2 "x" text="x" size=14\n  frame#n3 "B" layout=row\n    rect#n4 "r" w=1')
    b = schema.parse('frame#n1 "A" layout=row\n  frame#n3 "B" layout=row\n    text#n2 "x" text="y" size=14\n  rect#n5 "new" w=2')
    patch = schema.format_patch(schema.diff(a, b))
    assert schema.docs_equal(schema.apply_patch(a, patch), b)


def test_quoted_values_with_spaces_and_equals():
    doc = schema.parse('frame#n1 "Root"\n  text#n2 "Label" text="a = b \\"c\\""')
    out = schema.apply_patch(doc, 'set n2 text="hello world = 1"')
    assert schema.find(out, "n2")["props"]["text"] == "hello world = 1"


@pytest.mark.parametrize("bad", ["frobnicate n1", "set n99 fill=#000", "delete n1", "move n2 n2 0",
                                 "insert n2 0 text#n9 text=\"x\"", "insert n1 9 rect#n9", "set n2"])
def test_invalid_patches_raise(bad):
    doc = schema.parse('frame#n1 "Root" layout=col\n  text#n2 "T" text="hi" size=14')
    with pytest.raises(schema.PatchError):
        schema.apply_patch(doc, bad)


def test_reward_ordering():
    before = schema.parse('frame#n1 "R" layout=col gap=8\n  text#n2 "T" text="a" size=14 color=#111827')
    after = schema.parse('frame#n1 "R" layout=col gap=16\n  text#n2 "T" text="a" size=20 color=#111827')
    gold = "set n1 gap=16\nset n2 size=20"
    full = rewards.score(before, after, gold).reward
    partial = rewards.score(before, after, "set n1 gap=16").reward
    wrong = rewards.score(before, after, "set n2 color=#FF0000").reward
    invalid = rewards.score(before, after, "not a patch").reward
    assert full > partial > wrong > invalid == -1.0


def test_relaxed_props_accept_any_value_in_right_direction():
    doc = schema.parse('frame#n1 "R" layout=col\n  text#n2 "Title" text="t" size=20')
    after = schema.parse('frame#n1 "R" layout=col\n  text#n2 "Title" text="t" size=24')
    relax = [{"id": "n2", "prop": "size", "cmp": "gt"}]
    assert rewards.score(doc, after, "set n2 size=30", relax).exact
    assert not rewards.score(doc, after, "set n2 size=16", relax).exact
    assert not rewards.score(doc, after, "set n2 size=30").exact


def test_inserted_nodes_match_regardless_of_chosen_id():
    doc = schema.parse('frame#n1 "R" layout=col\n  text#n2 "T" text="a" size=14')
    after = schema.parse('frame#n1 "R" layout=col\n  text#n2 "T" text="a" size=14\n  text#n3 "S" text="b" size=14')
    assert rewards.score(doc, after, 'insert n1 1 text#n42 "S" text="b" size=14').exact


def test_lint_flags_low_contrast_and_off_scale():
    doc = schema.parse('frame#n1 "R" layout=col gap=7 fill=#FFFFFF\n  text#n2 "T" text="a" size=15 color=#F3F4F6')
    issues = rewards.lint(doc)
    assert {"contrast:n2", "type_scale:n2", "spacing:n1:gap"} <= set(issues)


def test_edits_never_target_ambiguous_labels():
    for seed in range(300):
        doc = generator.generate_design(seed, max_sections=3)
        for n, _ in edits.nodes(doc, lambda n, p: True):
            same = [m for m, _ in schema.walk(doc) if edits.label(m) == edits.label(n)]
            assert len(same) == 1


def test_goal_alternative_answers_score_exact():
    n = 0
    for seed in range(300):
        doc = generator.generate_design(seed, max_sections=3)
        for fn in edits.GOAL.values():
            ex = fn(doc, random.Random(seed))
            if ex is None:
                continue
            for alt, relax in ex.alts:
                patch = schema.format_patch(schema.diff(ex.before, alt))
                alts = [{"after": schema.serialize(alt), "relax": relax}]
                assert rewards.score(ex.before, ex.after, patch, ex.relax, alts).exact
                n += 1
    assert n > 50


def test_disabled_accepts_grey_fill_convention():
    for seed in range(100):
        doc = generator.generate_design(seed)
        ex = edits.disable_button(doc, random.Random(seed))
        if ex and ex.before is not None and schema.find(ex.before, ex.after["id"]):
            btn_id = next(k for k in schema.index_nodes(ex.after)
                          if schema.find(ex.after, k)["props"].get("opacity") == 0.4)
            lab_id = schema.find(ex.before, btn_id)["children"][0]["id"]
            alts = [{"after": schema.serialize(a), "relax": r} for a, r in ex.alts]
            s = rewards.score(ex.before, ex.after, f"set {btn_id} fill=#D1D5DB\nset {lab_id} color=#6B7280",
                              ex.relax, alts)
            assert s.exact
            return
    raise AssertionError("no disable_button example generated")


def test_patch_extraction_from_channel_format():
    doc = schema.parse('frame#n1 "R" layout=col\n  text#n2 "T" text="a" size=14')
    for raw in [" to=user<|message|>set n2 size=20<|eot|>",
                " to=self<|message|>bigger title<|eot|><|start|>assistant to=user<|message|>set n2 size=20",
                " to=user set n2 size=20",
                "```patch\nset n2 size=20\n```"]:
        assert schema.find(schema.apply_patch(doc, raw), "n2")["props"]["size"] == 20, raw


def test_glimmer15_reasoning_split_with_special_tokens():
    raw = (" to=self<|message|>make the title bigger; assistant notes<|eom|>"
           "<|start|>assistant to=user<|message|>set n2 size=20\nset n2 weight=700<|eot|>")
    for rct in (False, True):
        assert schema.strip_fences(raw, require_closed_think=rct) == "set n2 size=20\nset n2 weight=700"
    think, ans = schema.split_reasoning(raw, require_closed_think=True)
    assert think == "make the title bigger; assistant notes"
    assert ans == "set n2 size=20\nset n2 weight=700"
    truncated = " to=self<|message|>still thinking about the"
    assert schema.strip_fences(truncated) == ""
    assert schema.split_reasoning(truncated) == ("still thinking about the", "")


def test_placement_violations():
    from design_edit.rewards import placement_violations
    before = schema.parse('frame#n1 "List" layout=col\n  text#n2 "Alpha" text="Alpha" size=14\n'
                          '  text#n3 "Beta" text="Beta" size=14\n  text#n4 "Gamma" text="Gamma" size=14')
    ins = lambda i: schema.apply_patch(before, f'insert n1 {i} text#n9 "New" text="New" size=14')
    assert placement_violations("add a line below Beta", before, ins(2)) == []
    assert placement_violations("add a line below Beta", before, ins(1))            # above instead of below
    assert placement_violations("add a line above Beta", before, ins(1)) == []
    assert placement_violations("duplicate the Beta row underneath it", before, ins(2)) == []
    assert placement_violations("duplicate the Beta row underneath it", before, ins(1))
    assert placement_violations("make the list blue", before, ins(0)) == []         # no spatial cue
    moved = schema.apply_patch(before, "move n4 n1 0")
    assert placement_violations("move Gamma above Alpha", before, moved) == []
    # siblings merely shifted by an insert elsewhere are not "placed"
    assert placement_violations("put Alpha above Beta. Also add a line at the end", before, ins(3)) == []


def test_repair_outline_removes_leftover_stroke():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from repair_outline import repair_doc
    from design_edit.schema import parse

    before = parse('frame#n1 "Row" layout=row\n'
                   '  frame#n2 "Primary" fill=#2563EB\n'
                   '  frame#n3 "Secondary" fill=#FFFFFF stroke=#E5E7EB')
    after = parse('frame#n1 "Row" layout=row\n'
                  '  frame#n2 "Primary" fill=#2563EB\n'
                  '  frame#n3 "Secondary" fill=#2563EB stroke=#E5E7EB')
    assert repair_doc(before, after) == 1
    assert "stroke" not in after["children"][1]["props"]
    # an edit that only lightens the fill keeps its outline
    light = parse('frame#n1 "Row" layout=row\n'
                  '  frame#n2 "Primary" fill=#2563EB\n'
                  '  frame#n3 "Secondary" fill=#F3F4F6 stroke=#E5E7EB')
    assert repair_doc(before, light) == 0


def test_score_survives_named_color():
    from design_edit.rewards import score

    before = 'frame#n1 "Card" layout=col fill=#FFFFFF\n  text#n2 "Title" text="Hi" size=16 color=#111827'
    s = score(before, before.replace("color=#111827", "color=#FDE047"), "set n2 color=yellow")
    assert s.valid


def test_strip_fences_inkling2_format():
    from design_edit.schema import strip_fences

    raw = ("<|message_model|><|content_thinking|>Set the fill. set n1 fill=#000000<|end_message|>"
           "<|message_model|><|content_text|>set n21 fill=#2563EB<|end_message|><|content_model_end_sampling|>")
    assert strip_fences(raw) == "set n21 fill=#2563EB"
    assert strip_fences("<|message_model|><|content_thinking|>still thinking about it") == ""


def test_held_out_signature_flags_every_held_out_kind_and_not_plain_edits():
    import random as _r

    from design_edit import edits as E
    from design_edit.generator import generate_design as _gen
    from design_edit.leak import held_out_signature

    for name, fn in {**E.NOVEL, **E.GOAL}.items():
        hits = tries = 0
        for seed in range(200):
            ex = fn(_gen(seed, max_sections=3), _r.Random(seed))
            if ex is not None:
                tries += 1
                hits += held_out_signature(ex.before, ex.after) == name
        assert tries and hits == tries, (name, hits, tries)
    for name in ("change_text", "set_spacing", "reorder", "set_radius"):
        for seed in range(50):
            ex = E.FORWARD[name](_gen(seed, max_sections=3), _r.Random(seed))
            if ex is not None:
                assert held_out_signature(ex.before, ex.after) is None, name


def test_dsl_violations():
    from design_edit.leak import dsl_violations
    from design_edit.schema import apply_patch, parse

    doc = parse('frame#n1 "Page" layout=col gap=8 fill=#FFFFFF\n  text#n2 "T" text="Hi" size=14 color=#111827')
    assert dsl_violations(doc, apply_patch(doc, "set n2 size=16 color=#374151")) == []
    bad = apply_patch(doc, 'set n1 fill="linear-gradient(#fff,#000)" justify=space-between\nset n2 line_height=20')
    assert len(dsl_violations(doc, bad)) == 3


def test_strip_fences_think_block():
    from design_edit.schema import strip_fences

    assert strip_fences("<think>\nThe other buttons have no stroke.\n</think>\nset n5 fill=#2563EB") == "set n5 fill=#2563EB"
    assert strip_fences("<think>\nstill going") == ""


def test_strip_fences_gemma_thinking_channel():
    from design_edit.schema import strip_fences
    assert strip_fences("<|channel>thought\nThe button is n4.<channel|>set n4 fill=#2563EB") == "set n4 fill=#2563EB"
    assert strip_fences("<|channel>thought\nstill thinking") == ""


def test_checks_keep_in_keep_out_and_noop_renorm():
    from design_edit.checks import grade_checks
    before = ('frame#n1 "Page" layout=col w=400\n'
              '  frame#n2 "Save button" pad=8 fill=#2563EB radius=8\n'
              '    text#n3 "Save label" text="Save" size=14 color=#FFFFFF\n'
              '  text#n4 "Title" text="Hi" size=20 color=#111827')
    checks = [{"node": "n2", "prop": "opacity", "eq": 0.5}, {"node": "n2", "prop": "fill", "unchanged": True}]
    allowed = ["n2", "n3"]
    good = grade_checks(before, "set n2 opacity=0.5", checks, allowed)
    assert good["pass"] and good["score"] == 1.0
    noop = grade_checks(before, "", checks, allowed)
    assert not noop["pass"] and noop["score"] == 0.0
    overedit = grade_checks(before, "set n2 opacity=0.5\nset n4 size=24", checks, allowed)
    assert not overedit["pass"] and 0 < overedit["score"] < 1 and overedit["keep_out"] < 1
    wrong = grade_checks(before, "set n2 fill=#D1D5DB", checks, allowed)
    assert not wrong["pass"] and wrong["score"] < good["score"]
    assert not grade_checks(before, "set n9 opacity=0.5", checks, allowed)["valid"]


def test_checks_new_node_order_same():
    from design_edit.checks import grade_checks
    before = ('frame#n1 "Form" layout=col\n'
              '  frame#n2 "Field" layout=col\n'
              '    text#n3 "Label" text="Email" size=13\n'
              '    frame#n4 "Input" stroke=#E5E7EB\n'
              '  frame#n5 "Other" fill=#FFFFFF stroke=#E5E7EB')
    checks = [{"new_node": {"parent": "n2", "type": "text", "text_contains": "required",
                            "props": {"size": {"le": 13}}}},
              {"node": "n4", "prop": "stroke", "eq": "#dc2626"},
              {"same": ["n4", "n5"], "props": ["fill"]}]
    patch = 'set n4 stroke=#DC2626 fill=#FFFFFF\ninsert n2 2 text#n6 "Error" text="Email is required" size=12'
    r = grade_checks(before, patch, checks, ["n2", "n4"])
    assert r["pass"], r
    r2 = grade_checks(before, 'insert n2 0 text#n6 "Error" text="Required" size=12\nset n4 stroke=#DC2626',
                      checks + [{"order": ["n3", "n4", "n6"]}], ["n2", "n4"])
    assert not r2["pass"]


def test_vote_groups_answers_that_differ_only_in_new_ids_and_names():
    from design_edit.vote import canonical, vote

    b = 'frame#n1 "Root" layout=col gap=8\n  text#n2 "T" text="Hi" size=14 color=#111111'
    a1 = 'insert n1 1 text#n9 "Err" text="Bad" size=12 color=#DC2626'
    a2 = 'insert n1 1 text#n7 "Error msg" text="Bad" size=12 color=#DC2626'
    other = "set n2 size=16"
    assert canonical(b, a1) == canonical(b, a2)
    assert canonical(b, "nonsense") is None and canonical(b, "") is None
    assert vote(b, [other, a1, a2]) == 1
    assert vote(b, ["bad", "worse"]) == 0


def test_check_any_accepts_either_alternative():
    from design_edit.checks import eval_check
    from design_edit.schema import apply_patch, parse

    before = parse('frame#n1 "Page" layout=col\n  text#n2 "Unread" size=14')
    c = {"any": [{"node": "n2", "prop": "text", "eq": "Pending"}, {"node": "n2", "prop": "name", "eq": "Pending"}]}
    assert eval_check(c, before, apply_patch(before, 'set n2 text="Pending"')) is True
    assert eval_check(c, before, before) is False


def test_new_node_position_and_ds_aware_lint():
    from design_edit.checks import eval_check
    from design_edit.rewards import lint
    from design_edit.schema import apply_patch, parse

    before = parse('frame#n1 "Page" layout=col\n  text#n2 "A" size=14\n  text#n3 "B" size=14')
    after = apply_patch(before, 'insert n1 1 text#n9 "New" size=14')
    spec = {"new_node": {"parent": "n1", "type": "text"}}
    assert eval_check({**spec, "after": "n2"}, before, after) is True
    assert eval_check({**spec, "before": "n3"}, before, after) is True
    assert eval_check({**spec, "after": "n3"}, before, after) is False
    doc = parse('frame#n1 "Page" layout=col\n  text#n2 "A" size=15 color=#94A3B8')
    ds = "Type scale (size/weight): heading 24/700, body 15/400. Colors: disabled text #94A3B8, page #FFFFFF."
    assert lint(doc) and not lint(doc, ds)


def test_check_all_inside_any():
    from design_edit.checks import eval_check
    from design_edit.schema import apply_patch, parse

    before = parse('frame#n1 "Page" layout=col\n  text#n2 "A" size=14 weight=400')
    c = {"any": [{"all": [{"node": "n2", "prop": "size", "gt": 14}, {"node": "n2", "prop": "weight", "gt": 400}]},
                 {"node": "n2", "prop": "color", "eq": "#FF0000"}]}
    assert eval_check(c, before, apply_patch(before, "set n2 size=18 weight=600")) is True
    assert eval_check(c, before, apply_patch(before, "set n2 size=18")) is False


def test_check_problems_flags_inert_checks():
    from design_edit.checks import check_problems

    assert check_problems({"node": "n5", "unchanged": True})
    assert check_problems({"new_node": {"parent": "n1", "text": "Hi"}})
    assert check_problems({"node": "n5", "prop": "fill", "eq": "#FFFFFF", "child_of": "n2"})
    assert not check_problems({"any": [{"node": "n5", "prop": "fill", "eq": "#FFFFFF"},
                                       {"new_node": {"parent": "n1", "text_contains": "Hi"}, "after": "n3"}]})


def test_uncovered_changes():
    from design_edit.checks import uncovered_changes
    from design_edit.schema import apply_patch, parse

    b = parse('frame#n1 "P" layout=col\n  text#n2 "A" size=14 weight=400\n  text#n3 "B" size=14 weight=400')
    checks = [{"node": "n2", "prop": "weight", "eq": 600}]
    a = apply_patch(b, "set n2 weight=600\nset n3 weight=500\ninsert n1 2 text#n9 \"C\" size=14")
    assert uncovered_changes(b, a, checks) == ["n3.weight"]


def test_unquoted_number_label_matches_text_check():
    from design_edit.checks import eval_check
    from design_edit.schema import apply_patch, parse

    b = parse('frame#n1 "P" layout=col\n  text#n2 "Count" text="12"')
    a = apply_patch(b, "set n2 text=40")
    assert eval_check({"node": "n2", "prop": "text", "eq": "40"}, b, a) is True
    assert eval_check({"node": "n2", "prop": "text", "in": ["40", "41"]}, b, a) is True


def test_split_reasoning_token_ids_blank_lines_and_unclosed_thoughts():
    from design_edit.schema import split_reasoning, strip_fences

    class DummyGemmaTok:
        unk_token_id = 3

        def get_vocab(self):
            return {"<channel|>": 101, "<turn|>": 106}

        def convert_tokens_to_ids(self, t):
            return self.get_vocab().get(t, 3)

        def decode(self, ids, skip_special_tokens=True):
            table = {10: "thought\ncheck n2 and n3\nset n2 size=99", 101: "", 20: "set n2 size=18\n\n// second group\nset n3 size=16"}
            return "".join(table.get(i, "") for i in ids)

    tok = DummyGemmaTok()
    # Closed Gemma thought with blank line + comment inside multi-part patch: both ops preserved!
    th, ans = split_reasoning("thought\ncheck n2 and n3\nset n2 size=99set n2 size=18\n\n// second group\nset n3 size=16",
                              token_ids=[10, 101, 20], tokenizer=tok, require_closed_think=True)
    assert "check n2 and n3" in th
    assert ans == "set n2 size=18\n\n// second group\nset n3 size=16"

    # Unclosed Gemma thought containing a scratchpad op: returns empty answer instead of leaking set n2 size=99!
    th_cut, ans_cut = split_reasoning("thought\ncheck n2 and n3\nset n2 size=99",
                                      token_ids=[10], tokenizer=tok, require_closed_think=True)
    assert ans_cut == "" and "set n2 size=99" in th_cut

    # Qwen prompt-opened <think>: unclosed reasoning (even with a fenced draft inside) returns empty when thinking is on.
    assert strip_fences("Let me draft:\n```patch\nset n2 size=20\n```\nWait, check n3...", require_closed_think=True) == ""
    th_q, ans_q = split_reasoning("The title is n2.\n</think>\nset n2 size=20<turn|><pad>", require_closed_think=True)
    assert th_q == "The title is n2." and ans_q == "set n2 size=20"


def test_keep_out_catches_disallowed_inserts_and_allows_checked_parents():
    from design_edit.checks import grade_checks

    before = ('frame#n1 "Page" layout=col\n'
              '  frame#n2 "Header" layout=row\n'
              '    text#n3 "Title" text="Home" size=20\n'
              '  frame#n4 "Footer" layout=row\n'
              '    text#n5 "Copy" text="2026" size=12')
    checks = [{"node": "n3", "prop": "text", "eq": "Dashboard"}]
    # Hallucinating a new child under disallowed Footer (n4) must fail keep_out!
    bad = grade_checks(before, 'set n3 text="Dashboard"\ninsert n4 1 text#n9 "Extra" text="Hi" size=12', checks, ["n3"])
    assert not bad["pass"] and bad["keep_out"] < 1.0 and "n4 new child inserted" in bad["why"]

    # When a new_node check explicitly targets sibling after="n5" (parent n4), inserting under n4 is permitted.
    checks_ins = [{"new_node": {"type": "text", "text_contains": "Terms"}, "after": "n5"}]
    ok = grade_checks(before, 'insert n4 1 text#n9 "Terms" text="Terms" size=12', checks_ins, [])
    assert ok["pass"] and ok["keep_out"] == 1.0


def test_pattern_copy_lint_exemption_and_empty_after_score():
    from design_edit.rewards import new_lint_issues, score
    from design_edit.schema import apply_patch, parse

    ds = "Type scale (size/weight): heading 24/700, body 14/400. Spacing scale: 4, 8, 16, 24. Corner radius: 12 (pills 999)."
    before = parse('frame#n1 "List" layout=col gap=16\n'
                   '  frame#n2 "Card A" layout=col pad=12 radius=6 fill=#FFFFFF\n'
                   '    text#n3 "Label A" text="One" size=15 color=#111827')
    # Copying Card A's existing off-system radius=6, pad=12, size=15 onto a new Card B is exempt under Rule 6.
    copied = apply_patch(before, 'insert n1 1 frame#n10 "Card B" layout=col pad=12 radius=6 fill=#FFFFFF\n'
                                 'insert n10 0 text#n11 "Label B" text="Two" size=15 color=#111827')
    assert new_lint_issues(before, copied, ds) == set()

    # Inventing a brand-new off-system radius=5 and odd pad="7 15" on a new node IS flagged.
    invented = apply_patch(before, 'insert n1 1 frame#n10 "Card B" layout=col pad="7 15" radius=5 fill=#FFFFFF')
    assert {"radius:n10", "spacing:n10:pad"} <= new_lint_issues(before, invented, ds)

    # Empty `after` on unlabeled prompts must not crash score().
    s = score(before, "", "set n3 size=14")
    assert s.valid and not s.exact


def test_lora_config_gemma_dense_and_moe(monkeypatch):
    import sys
    import types
    from design_edit import lora

    class FakeLoraConfig:
        def __init__(self, **kw):
            self.kw = kw

    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(LoraConfig=FakeLoraConfig))
    dense = lora.build_peft_config("google/gemma-4-31B-it", r=32)
    assert dense.kw["target_modules"] == lora.DECODER_LINEAR_TARGETS
    assert "vision_tower" in dense.kw["exclude_modules"]
    assert "target_parameters" not in dense.kw

    moe = lora.build_peft_config("google/gemma-4-26B-A4B-it", r=16)
    assert moe.kw["target_parameters"] == ["experts.gate_up_proj", "experts.down_proj"]
    assert "router" in moe.kw["exclude_modules"]

    with pytest.raises(ValueError, match="unsloth"):
        lora.build_bnb_config("google/gemma-4-26B-A4B-it")


def test_build_v14_rl_screen_disjoint_and_review_turns():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_v14_rl import build_rl_splits

    before = 'frame#n1 "Page" layout=col\n  text#n2 "Title" text="Old" size=16 color=#111827'
    ds = "Type scale (size/weight): body 16/400. Spacing scale: 8, 16. Corner radius: 8."
    rows, traces = [], []
    for i in range(6):
        prompt = [{"role": "system", "content": "sys"},
                  {"role": "user", "content": f"Design system:\n{ds}\n\nDesign:\n{before}\n\nRequest: Set title to New"}]
        rows.append({
            "prompt": prompt, "before": before, "after": before.replace('"Old"', '"New"'),
            "relax": "[]", "kind": "v3_multi_step", "instruction": "Set title to New",
            "checks": '[{"node": "n2", "prop": "text", "eq": "New"}]', "allowed": '["n2"]',
            "criteria": '["Title says New", "Nothing unrelated to the request changes."]',
            "design_system": ds, "screen": f"scr_{i // 2}", "item_id": f"it_{i}",
        })
        traces.append({
            "index": i,
            "samples": [
                {"text": '<|channel>thought\nok<channel|>set n2 text="New"', "finished": True},
                {"text": '<|channel>thought\nwrong<channel|>set n2 size=20', "finished": True},
            ],
        })

    train, heldout = build_rl_splits(rows, traces, n_heldout=2, include_review_turns=True, review_ratio=0.5, seed=7)
    train_screens = {r["screen"] for r in train}
    held_screens = {r["screen"] for r in heldout}
    assert train_screens.isdisjoint(held_screens)
    assert any(r["turn"] == "review_repair" for r in train)
    assert all(r["design_system"] == ds for r in train + heldout)


def test_grade_eval_v2_split_and_paired_ci(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import grade_eval_v2

    monkeypatch.setattr(grade_eval_v2, "grade", lambda *a, **kw: [True])
    before = 'frame#n1 "Page" layout=col\n  text#n2 "Title" text="Old" size=16 color=#111827'
    ds_file = tmp_path / "ev.jsonl"
    rows = [
        {"before": before, "instruction": "Set title to New", "criteria": '["Title says New"]',
         "design_system": "", "kind": "v3_goal", "split": "dev"},
        {"before": before, "instruction": "Set title to New", "criteria": '["Title says New"]',
         "design_system": "", "kind": "v3_goal", "split": "test"},
    ]
    ds_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out_a = tmp_path / "a.json"
    out_b = tmp_path / "b.json"
    out_a.write_text(json.dumps({"rows": [{"output": 'set n2 text="New"'}, {"output": ""}]}))
    out_b.write_text(json.dumps({"rows": [{"output": ""}, {"output": 'set n2 text="New"'}]}))

    monkeypatch.setattr(sys, "argv", [
        "grade_eval_v2.py", "--dataset", str(ds_file),
        "--outputs", str(out_a), str(out_b), "--names", "A", "B",
        "--split", "dev", "--paired-baseline", "A", "--cache", str(tmp_path / "cache.json"),
    ])
    grade_eval_v2.main()
    captured = capsys.readouterr().out
    assert '"n": 1' in captured
    assert "B                        pass: -1.000" in captured


def test_eval_sweep_helpers(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_v14_1_eval_sweep as sweep

    jid = sweep.parse_job_id("✓ Job started\n  id: 6b0bbbbd54072e8b716fc933\n  name: v14-1-grpo-gemma")
    assert jid == "6b0bbbbd54072e8b716fc933"
    assert sweep.job_stage({"status": {"stage": "RUNNING"}}) == "RUNNING"
    metrics = sweep.parse_step_metrics(
        "noise\n{'loss': '-0.06', 'rewards/checks_reward/mean': '0.639', 'epoch': '0.018'}\n"
        "{'loss': '-0.06', 'rewards/checks_reward/mean': '0.639', 'epoch': '0.018'}\n"
    )
    assert len(metrics) == 1
    assert metrics[0]["rewards/checks_reward/mean"] == "0.639"
    rep = tmp_path / "rep.md"
    sweep.write_report({"train_job_id": jid, "train_stage": "RUNNING", "train_metrics": metrics, "checkpoints": {}}, rep)
    assert "0.639" in rep.read_text()


def test_grade_eval_v2_checks_only_and_null_cache():
    import sys
    from pathlib import Path
    from unittest.mock import patch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import grade_eval_v2

    before = 'frame#n1 "Root" layout=col w=400\n  text#n2 "Title" text="Old" size=16 color=#111827'
    row = {
        "before": before,
        "instruction": "Set title to New",
        "criteria": '["Title says New"]',
        "checks": '[{"node": "n2", "prop": "text", "eq": "New"}]',
        "allowed": '["n2"]',
        "design_system": "",
        "kind": "v3_direct",
    }
    cache = {}
    with patch.object(grade_eval_v2, "grade", return_value=None):
        res = grade_eval_v2.grade_row(row, 'set n2 text="New"', cache, "dummy-judge")
        assert res["pass"] is None
        assert cache == {}  # failed judge call must never poison cache with None

    det_ok = grade_eval_v2.grade_row(row, 'set n2 text="New"', cache, "dummy-judge", checks_only=True)
    assert det_ok["pass"] is True and det_ok["det_pass"] is True
    det_bad = grade_eval_v2.grade_row(row, 'set n2 text="Wrong"', cache, "dummy-judge", checks_only=True)
    assert det_bad["pass"] is False and det_bad["det_pass"] is False


def test_geometry_format_issue_details_and_describe_cache():
    from design_edit.geometry import Renderer, format_issue_details
    from design_edit.schema import parse

    doc = parse(
        'frame#n1 "Page" layout=col w=960\n'
        '  frame#n2 "CardsRow" layout=row\n'
        '    frame#n10 "StarterCard" layout=col w=280 h=180\n'
        '      frame#n23 "ProBtn" layout=row w=264 h=38\n'
        '      text#n25 "AnnualNote" text="Save 20% annually" w=140 size=12\n'
        '    frame#n20 "ProCard" layout=col w=280 h=180\n'
        '  frame#n30 "Modal" w=320'
    )
    boxes = {
        "n1": {"x": 0, "y": 0, "w": 960, "h": 600, "sw": 960, "cw": 960, "sh": 600, "ch": 600, "parent": None, "text": False},
        "n2": {"x": 32, "y": 80, "w": 560, "h": 180, "sw": 560, "cw": 560, "sh": 180, "ch": 180, "parent": "n1", "text": False},
        "n10": {"x": 32, "y": 80, "w": 280, "h": 180, "sw": 280, "cw": 280, "sh": 180, "ch": 180, "parent": "n2", "text": False},
        "n20": {"x": 296, "y": 80, "w": 280, "h": 180, "sw": 280, "cw": 280, "sh": 180, "ch": 180, "parent": "n2", "text": False},
        "n23": {"x": 40, "y": 242, "w": 264, "h": 38, "sw": 264, "cw": 264, "sh": 38, "ch": 38, "parent": "n10", "text": False},
        "n25": {"x": 40, "y": 120, "w": 140, "h": 18, "sw": 196, "cw": 140, "sh": 18, "ch": 18, "parent": "n10", "text": True},
        "n30": {"x": 720, "y": 40, "w": 320, "h": 200, "sw": 320, "cw": 320, "sh": 200, "ch": 200, "parent": "n1", "text": False},
    }
    details = format_issue_details(
        doc, boxes, {"clip:n23", "text_overflow:n25", "offscreen:n30", "overlap:n10|n20"}
    )
    assert len(details) == 4
    assert 'clip:n23 (n23 "ProBtn" [w=264px, h=38px] overflows parent n10 "StarterCard" [w=280px, h=180px] on bottom by 20px)' == details[0]
    assert 'offscreen:n30 (n30 "Modal" [x=720px, w=320px] extends past root n1 "Page" [w=960px] on right by 80px)' == details[1]
    assert 'overlap:n10|n20 (siblings n10 "StarterCard" [x=32px..312px, y=80px..260px] and n20 "ProCard" [x=296px..576px, y=80px..260px] overlap by 16px x 180px)' == details[2]
    assert 'text_overflow:n25 (n25 "AnnualNote" text scrollWidth=196px exceeds box width=140px by 56px)' == details[3]

    # Verify Renderer.describe_new_issues reuses _boxes_cache with zero extra boxes() calls.
    before_doc = parse('frame#n1 "Page" layout=col w=960\n  text#n25 "AnnualNote" text="Short" w=140 size=12')
    after_doc = parse('frame#n1 "Page" layout=col w=960\n  text#n25 "AnnualNote" text="Save 20% annually" w=140 size=12')
    rend = Renderer()
    calls = []

    def fake_boxes(d):
        calls.append(d["id"])
        is_long = "Save 20%" in str(d["children"][0]["props"].get("text", ""))
        return {
            "n1": {"x": 0, "y": 0, "w": 960, "h": 100, "sw": 960, "cw": 960, "sh": 100, "ch": 100, "parent": None, "text": False},
            "n25": {"x": 0, "y": 0, "w": 140, "h": 18, "sw": 196 if is_long else 60, "cw": 140, "sh": 18, "ch": 18, "parent": "n1", "text": True},
        }

    rend.boxes = fake_boxes
    assert rend.describe_new_issues(before_doc, before_doc) == []
    assert len(calls) == 1  # cached on second lookup
    out = rend.describe_new_issues(before_doc, after_doc)
    assert len(out) == 1 and "exceeds box width=140px by 56px" in out[0]
    assert len(calls) == 2  # only 1 render for after_doc; describe_new_issues reused _boxes_cache!


def test_review_message_and_eval_model_review_geometry(monkeypatch):
    import sys
    import types
    from pathlib import Path
    from design_edit.revise import review_message

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_model
    from build_v14_rl import build_rl_splits

    before = 'frame#n1 "Page" layout=col w=400\n  frame#n2 "Card" layout=col w=200 h=80\n    text#n3 "Label" text="Old" size=14'
    prompt = [{"role": "system", "content": "sys"},
              {"role": "user", "content": f"Design system:\nSpacing scale: 8, 16.\n\nDesign:\n{before}\n\nRequest: Update label"}]

    class CleanRenderer:
        def describe_new_issues(self, b, a):
            return []

    class BrokenLayoutRenderer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def new_issues(self, b, a):
            from design_edit.schema import serialize
            return {"clip:n3"} if "size=48" in serialize(a) else set()

        def describe_new_issues(self, b, a):
            if self.new_issues(b, a):
                return ['clip:n3 (n3 "Label" [w=180px, h=64px] overflows parent n2 "Card" [w=200px, h=80px] on bottom by 16px)']
            return []

    class ExplodingRenderer:
        def describe_new_issues(self, b, a):
            raise RuntimeError("browser crashed")

    plain = review_message(prompt, 'set n3 text="New"')
    # Clean edit with renderer attached must be byte-for-byte identical to plain review_message!
    assert review_message(prompt, 'set n3 text="New"', renderer=CleanRenderer()) == plain
    # Renderer crash must degrade gracefully to plain review_message.
    assert review_message(prompt, 'set n3 text="New"', renderer=ExplodingRenderer()) == plain

    # Layout-breaking patch receives exact Chromium pixel diagnostics in Turn-2 review_message.
    with_geo = review_message(prompt, 'set n3 text="New" size=48', renderer=BrokenLayoutRenderer())
    assert "Layout issues introduced by your patch (rendered in Chromium):" in with_geo
    assert 'overflows parent n2 "Card" [w=200px, h=80px] on bottom by 16px' in with_geo
    assert "Fix the layout issues your patch introduced without changing unrelated elements." in with_geo

    # Verify eval_model.review_content wires --review-geometry cleanly without turning on multimodal images.
    monkeypatch.setattr(eval_model, "_renderer", lambda: BrokenLayoutRenderer())
    monkeypatch.setattr(eval_model, "ARGS", types.SimpleNamespace(
        review_geometry=True, strict_review_scope=False, review_image=False
    ))
    rc = eval_model.review_content(prompt, 'set n3 text="New" size=48')
    assert isinstance(rc, str) and "overflows parent n2" in rc

    # Verify build_v14_rl --geometry threads renderer diagnostics into Turn-2 review_repair prompts.
    import design_edit.geometry as geo_mod
    monkeypatch.setattr(geo_mod, "Renderer", BrokenLayoutRenderer)
    rows, traces = [], []
    for i in range(4):
        rows.append({
            "prompt": prompt, "before": before, "after": before.replace('"Old"', '"New"'),
            "relax": "[]", "kind": "v3_multi_step", "instruction": "Update label",
            "checks": '[{"node": "n3", "prop": "text", "eq": "New"}]', "allowed": '["n3"]',
            "criteria": '["Label says New"]', "design_system": "Spacing scale: 8, 16.",
            "screen": f"s_{i}", "item_id": f"id_{i}",
        })
        traces.append({
            "index": i,
            "samples": [
                {"text": '<|channel>thought\nok<channel|>set n3 text="New"', "finished": True},
                {"text": '<|channel>thought\nbig<channel|>set n3 text="New" size=48', "finished": True},
            ],
        })
    tr, _ = build_rl_splits(rows, traces, n_heldout=1, include_review_turns=True, review_ratio=1.0,
                            confirm_share=0.0, check_geometry=True, seed=3)
    repairs = [r for r in tr if r["turn"] == "review_repair"]
    assert repairs and "overflows parent n2" in repairs[0]["prompt"][-1]["content"]


def test_strip_redundant_judge_diff_render_and_vision_rl(monkeypatch):
    import sys
    import types
    from pathlib import Path
    from design_edit.checks import grade_checks, strip_redundant_judge_checks
    from design_edit.render import diff_highlight_ids, to_diff_html
    from design_edit.schema import apply_patch, parse

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_model
    from build_v14_rl import build_rl_splits, synthesize_over_edit

    # 1. Redundant judge tags stripped cleanly; f0029i1 gets deterministic accent/fill check.
    raw_cks = '[{"node": "n2", "prop": "text", "eq": "New"}, {"judge": "Nothing unrelated to the request changes."}]'
    cleaned = strip_redundant_judge_checks(raw_cks)
    assert '"judge"' not in cleaned
    f29 = strip_redundant_judge_checks('[{"node": "n50", "prop": "color", "eq": "#71717A"}, {"judge": "selected"}]', "f0029i1")
    assert '"judge"' not in f29 and '"n45"' in f29

    # 2. Annotated BEFORE | AFTER diff highlights changed, deleted, and sibling nodes.
    before = parse(
        'frame#n1 "Page" layout=col gap=16\n'
        '  frame#n2 "Cards" layout=row gap=12\n'
        '    frame#n10 "CardA" layout=col pad=16 fill=#FFFFFF\n'
        '      text#n11 "TitleA" text="One" size=14 weight=400\n'
        '    frame#n20 "CardB" layout=col pad=16 fill=#FFFFFF\n'
        '      text#n21 "TitleB" text="Two" size=14 weight=400'
    )
    after = apply_patch(before, 'set n10 fill=#EEF2FF\ndelete n21\ninsert n10 1 text#n30 "Tag" text="New" size=12')
    changed, deleted, siblings = diff_highlight_ids(before, after)
    assert {"n10", "n30"} <= changed
    assert deleted == {"n21"}
    assert "n20" in siblings
    diff_html = to_diff_html(before, after)
    assert "BEFORE (Original" in diff_html and "AFTER (Your patch" in diff_html
    assert "n10" in diff_html and "n30" in diff_html and "n20" in diff_html

    # 3. eval_model --review-image uses diff_screenshot and places image blocks BEFORE text (gemma-trainer rule).
    class FakeDiffRenderer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def new_issues(self, b, a):
            return set()

        def describe_new_issues(self, b, a):
            return []

        def diff_screenshot(self, b, a):
            return b"DIFF_PNG_BYTES"

        def crop(self, d, fid):
            return b"CROP_PNG_BYTES"

    b_str = 'frame#n1 "Page" layout=col gap=16\n  frame#n2 "DecoyBar" layout=row pad=12\n  text#n3 "Title" text="Old" size=16 weight=400'
    prompt = [{"role": "system", "content": "sys"},
              {"role": "user", "content": f"Design system:\nSpacing scale: 8, 16.\n\nDesign:\n{b_str}\n\nRequest: Set title to New"}]
    monkeypatch.setattr(eval_model, "_renderer", lambda: FakeDiffRenderer())
    monkeypatch.setattr(eval_model, "_RENDERER", FakeDiffRenderer())
    monkeypatch.setattr(eval_model, "ARGS", types.SimpleNamespace(
        review_image=True, raw_review_image=False, review_geometry=False,
        no_review_geometry=False, strict_review_scope=False,
    ))
    parts = eval_model.review_content(prompt, 'set n3 text="New"')
    assert isinstance(parts, list) and parts[0]["type"] == "image_url" and parts[-1]["type"] == "text"
    assert "side-by-side BEFORE | AFTER" in parts[-1]["text"]

    # 4. build_v14_rl generates review_revert decoy rows, strips judge tags, and attaches Vision diff PNGs.
    import design_edit.geometry as geo_mod
    monkeypatch.setattr(geo_mod, "Renderer", FakeDiffRenderer)
    over = synthesize_over_edit(parse(b_str), 'set n3 text="New"', '["n3"]', __import__("random").Random(0))
    assert over is not None and "n2" in over
    assert not grade_checks(b_str, over, '[{"node": "n3", "prop": "text", "eq": "New"}]', '["n3"]')["pass"]

    rows, traces = [], []
    p0 = [{"role": "system", "content": "sys"},
          {"role": "user", "content": f"Design system:\nSpacing scale: 8, 16.\n\nDesign:\n{b_str}\n\nRequest: Set title to New"}]
    for i in range(6):
        rows.append({
            "prompt": p0, "before": b_str, "after": b_str.replace('"Old"', '"New"'),
            "relax": "[]", "kind": "v3_goal", "instruction": "Set title to New",
            "checks": '[{"node": "n3", "prop": "text", "eq": "New"}, {"judge": "Nothing unrelated to the request changes."}]',
            "allowed": '["n3"]', "criteria": '["Title says New"]',
            "design_system": "Spacing scale: 8, 16.", "screen": f"sc_{i}", "item_id": f"it_{i}",
        })
        traces.append({
            "index": i,
            "samples": [
                {"text": '<|channel>thought\nok<channel|>set n3 text="New"', "finished": True},
                {"text": '<|channel>thought\nmiss<channel|>set n3 size=18', "finished": True},
            ],
        })
    tr_vis, _ = build_rl_splits(rows, traces, n_heldout=1, include_review_turns=True, review_ratio=1.0,
                                confirm_share=0.3, revert_share=0.3, review_vision=True, seed=5)
    assert all('"judge"' not in r["checks"] for r in tr_vis)
    turns = {r["turn"] for r in tr_vis}
    assert {"first", "review_repair", "review_revert", "review_confirm"} <= turns
    rev_row = next(r for r in tr_vis if r["turn"] == "review_revert")
    assert rev_row["images"] == [b"DIFF_PNG_BYTES"]
    assert rev_row["prompt"][-1]["content"][0]["type"] == "image"
    assert rev_row["prompt"][-1]["content"][1]["type"] == "text"
    from datasets import Dataset
    ds_arrow = Dataset.from_list([{k: v for k, v in r.items() if k != "images"} for r in tr_vis])
    assert len(ds_arrow) == len(tr_vis)


def test_inkling2_token_id_split_and_lora_mapping():
    import re
    from design_edit.lora import (
        INKLING_ATTN_REGEX,
        _inkling_safetensor_key,
        is_inkling,
        stop_token_ids,
    )
    from design_edit.schema import split_reasoning

    class FakeInklingTokenizer:
        eos_token_id = 200006
        unk_token_id = None
        _vocab = {
            "<|message_model|>": 200001,
            "<|content_thinking|>": 200008,
            "<|content_text|>": 200004,
            "<|end_message|>": 200010,
            "<|content_model_end_sampling|>": 200006,
            "check_n10": 10,
            "set_patch": 11,
            "trailing_tool": 12,
        }

        def get_vocab(self):
            return dict(self._vocab)

        def convert_tokens_to_ids(self, tok: str):
            return self._vocab.get(tok, -1)

        def decode(self, ids, skip_special_tokens: bool = False):
            inv = {v: k for k, v in self._vocab.items()}
            parts = []
            for tid in ids:
                s = inv.get(tid, "")
                if skip_special_tokens and tid >= 200000:
                    continue
                if s == "check_n10":
                    parts.append("Let us check n10.")
                elif s == "set_patch":
                    parts.append("set n10 gap=16\n\nset n12 color=#111827")
                elif s == "trailing_tool":
                    parts.append("JUNK")
                else:
                    parts.append(s)
            return "".join(parts)

    tok = FakeInklingTokenizer()
    ids = [200001, 200008, 10, 200010, 200001, 200004, 11, 200010, 12, 200006]
    stripped = tok.decode(ids, skip_special_tokens=True)
    th, ans = split_reasoning(stripped, ids, tokenizer=tok, require_closed_think=True)
    assert th == "Let us check n10."
    assert ans == "set n10 gap=16\n\nset n12 color=#111827"

    unclosed = [200001, 200008, 10]
    th2, ans2 = split_reasoning(tok.decode(unclosed, skip_special_tokens=True), unclosed,
                                tokenizer=tok, require_closed_think=True)
    assert th2 == "Let us check n10." and ans2 == ""

    stops = stop_token_ids(tok)
    assert 200006 in stops and 200010 not in stops

    assert is_inkling("caveman-so/caveling-2-mini")
    assert is_inkling("thinkingmachines/Inkling-2-Mini")
    assert not is_inkling("google/gemma-4-31B-it")

    pat = re.compile(INKLING_ATTN_REGEX)
    expected = {
        "q_proj.linear": "wq_du",
        "k_proj.linear": "wk_dv",
        "v_proj.linear": "wv_dv",
        "relative_position_bias.linear": "wr_du",
        "o_proj.linear": "wo_ud",
        "o_proj.gate_proj": "gate_attn",
        "sink_proj": "attn_sink_proj",
    }
    for mod, native in expected.items():
        full = f"base_model.model.model.language_model.layers.11.self_attn.{mod}"
        assert pat.match(full), full
        assert _inkling_safetensor_key(full) == f"model.llm.layers.11.attn.{native}.weight"
    assert (
        _inkling_safetensor_key("base_model.model.model.language_model.layers.5.self_attn.k_proj.sconv.weight_proj")
        == "model.llm.layers.5.attn.k_sconv.weight_proj"
    )
    assert (
        _inkling_safetensor_key("base_model.model.model.language_model.layers.6.q_message_gate.down_proj")
        == "model.llm.layers.6.controllers.attn.down_weight"
    )
    for forbidden in (
        "base_model.model.model.vision_tower.layers.0.self_attn.q_proj",
        "base_model.model.model.language_model.layers.6.mlp.gate",
        "base_model.model.model.language_model.layers.6.attention_message_gate.down_proj",
        "base_model.model.lm_head",
    ):
        assert not pat.match(forbidden), forbidden


def test_patch_inkling_chunked_attention_equivalence(monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    import types
    import torch.nn as nn
    import torch.nn.functional as F
    from design_edit.lora import patch_inkling_chunked_attention

    def repeat_kv(x, n_rep):
        return x if n_rep == 1 else x[:, :, None, :, :].expand(x.shape[0], x.shape[1], n_rep, x.shape[2], x.shape[3]).reshape(x.shape[0], x.shape[1] * n_rep, x.shape[2], x.shape[3])

    def orig_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None, **kw):
        ks = repeat_kv(key, module.num_key_value_groups)
        vs = repeat_kv(value, module.num_key_value_groups)
        aw = torch.matmul(query, ks.transpose(2, 3)) * scaling + position_bias + attention_mask
        comb = torch.cat([aw, sinks], dim=-1).float()
        probs = F.softmax(comb, dim=-1)[..., :-1].to(query.dtype)
        return torch.matmul(probs, vs).transpose(1, 2).contiguous(), probs

    class DummyBias(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 4
            self.rel_extent = 8
            self.linear = nn.Linear(16, 4 * 4, bias=False)
            self.norm = lambda x, _pos: x
            self.proj = nn.Parameter(torch.randn(4, 8))

        def forward(self, hidden_states, relative_distance, position_ids):
            rs = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
            rl = (rs @ self.proj).transpose(1, 2)
            gi = relative_distance.clamp(0, self.rel_extent - 1).expand(*rl.shape[:2], -1, -1)
            return rl.gather(-1, gi).masked_fill((relative_distance < 0) | (relative_distance >= self.rel_extent), 0.0)

    fake_mod = types.ModuleType("transformers.models.inkling2_loop.modeling_inkling2_loop")
    fake_mod.repeat_kv = repeat_kv
    fake_mod.eager_attention_forward = orig_eager
    fake_mod.Inkling2LoopRelativePositionBias = DummyBias
    for pkg in ("transformers", "transformers.models", "transformers.models.inkling2_loop"):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "transformers.models.inkling2_loop.modeling_inkling2_loop", fake_mod)

    torch.manual_seed(0)
    bias_mod = DummyBias()
    attn_mod = types.SimpleNamespace(num_key_value_groups=2, training=False)
    hs0 = torch.randn(2, 19, 16, requires_grad=True)
    q0 = torch.randn(2, 4, 19, 8, requires_grad=True)
    k0 = torch.randn(2, 2, 19, 8, requires_grad=True)
    v0 = torch.randn(2, 2, 19, 8, requires_grad=True)
    sk0 = torch.randn(2, 4, 19, 1, requires_grad=True)
    pos = torch.arange(19)
    rd = pos[:, None] - pos[None, :]
    am = torch.triu(torch.full((1, 1, 19, 19), -1e9), diagonal=1)

    pb_ref = bias_mod(hs0, rd, pos)
    out_ref, _ = orig_eager(attn_mod, q0, k0, v0, am, 8**-0.5, position_bias=pb_ref, sinks=sk0)
    out_ref.sum().backward()
    ref_grads = [t.grad.clone() for t in (hs0, q0, k0, v0, sk0)]

    for t in (hs0, q0, k0, v0, sk0):
        t.grad = None
    assert patch_inkling_chunked_attention(q_chunk=5)
    pb_new = bias_mod(hs0, rd, pos)
    assert isinstance(pb_new, tuple)
    out_new, _ = fake_mod.eager_attention_forward(attn_mod, q0, k0, v0, am, 8**-0.5, position_bias=pb_new, sinks=sk0)
    out_new.sum().backward()

    assert torch.allclose(out_ref, out_new, atol=1e-5, rtol=1e-4)
    for g_ref, t_new in zip(ref_grads, (hs0, q0, k0, v0, sk0), strict=True):
        assert torch.allclose(g_ref, t_new.grad, atol=1e-5, rtol=1e-4)


def test_resolve_revision_composes_incremental_and_falls_back():
    from design_edit.revise import resolve_revision

    before_dsl = 'frame#n1 "Root" layout=col gap=8\n  text#n2 "Title" text="Hi" size=16'
    prompt = [{"role": "user", "content": f"Design:\n{before_dsl}\n\nRequest: add a divider and tweak size."}]
    draft = (
        '<|content_thinking|>insert divider<|end_message|><|message_model|><|content_text|>'
        'insert n1 1 rect#n84 "Divider" w=100 h=2 fill=#E5E7EB<|end_message|>'
    )
    # 1. Incremental Turn-2 delta targeting inserted node n84 composes cleanly with draft:
    inc_rev = (
        "<|content_thinking|>make divider 1px<|end_message|><|message_model|><|content_text|>"
        "set n84 h=1<|end_message|>"
    )
    out = resolve_revision(prompt, draft, inc_rev, require_closed_think=True)
    th, ans = schema.split_reasoning(out, require_closed_think=True)
    assert th == "make divider 1px"
    applied = schema.apply_patch(schema.parse(before_dsl), ans.strip())
    assert schema.find(applied, "n84")["props"]["h"] == 1

    # 2. Complete valid Turn-2 patch is returned unchanged:
    full_rev = '<|content_thinking|>ok<|end_message|><|message_model|><|content_text|>set n2 size=20<|end_message|>'
    assert resolve_revision(prompt, draft, full_rev, require_closed_think=True) == full_rev

    # 3. Broken Turn-2 PatchError falls back to valid Turn-1 draft instead of clobbering it:
    bad_rev = '<|content_thinking|>oops<|end_message|><|message_model|><|content_text|>set n999 size=20<|end_message|>'
    assert resolve_revision(prompt, draft, bad_rev, require_closed_think=True) == draft

    # 4. Unclosed Turn-2 thinking block falls back to Turn-1 draft:
    unclosed = "<|content_thinking|>looping forever without end"
    assert resolve_revision(prompt, draft, unclosed, require_closed_think=True) == draft


def test_merge_inkling_native_safetensors_preserves_quant_and_subdirs(tmp_path, monkeypatch):
    import json
    import sys
    import types
    import numpy as np
    import huggingface_hub
    from design_edit.lora import merge_inkling_native_safetensors

    class FakeTensor:
        def __init__(self, arr, dtype="bf16"):
            self.arr = np.asarray(arr)
            self.dtype = dtype

        def to(self, dtype):
            if dtype == "fp32":
                return FakeTensor(self.arr.astype(np.float32), "fp32")
            return FakeTensor(self.arr.astype(np.float32), str(dtype))

        def __matmul__(self, other):
            return FakeTensor(self.arr @ other.arr, "fp32")

        def __mul__(self, scale):
            return FakeTensor(self.arr * scale, self.dtype)

        def __add__(self, other):
            return FakeTensor(self.arr + other.arr, "fp32")

    saved = {}
    base_st = {
        "model.llm.layers.0.attn.wq_du.weight": FakeTensor(np.ones((4, 6), dtype=np.float32), "bf16"),
        "model.llm.layers.0.mlp.experts.0.w1.weight": FakeTensor(np.array([1, 2, 3, 4], dtype=np.uint8), "uint8"),
    }
    ad_st = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": FakeTensor(np.full((2, 6), 0.5, dtype=np.float32)),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight": FakeTensor(np.full((4, 2), 0.25, dtype=np.float32)),
    }

    fake_torch = types.SimpleNamespace(float32="fp32", bfloat16="bf16", Tensor=FakeTensor)
    fake_st = types.ModuleType("safetensors")

    class _SafeOpen:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def metadata(self):
            return {"format": "pt"}

        def keys(self):
            return list(base_st.keys())

        def get_tensor(self, k):
            return base_st[k]

    fake_st.safe_open = _SafeOpen
    fake_st_torch = types.ModuleType("safetensors.torch")
    fake_st_torch.load_file = lambda *_a, **_kw: ad_st
    fake_st_torch.save_file = lambda tensors, dst, metadata=None: saved.update(tensors=tensors, dst=dst, metadata=metadata)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    base_dir = tmp_path / "base"
    (base_dir / "tiktoken").mkdir(parents=True)
    (base_dir / "tiktoken" / "tokenizer.model").write_text("dummy_tiktoken")
    (base_dir / "hf_quant_config.json").write_text('{"quant_algo": "NVFP4"}')
    (base_dir / "model-00001-of-00001.safetensors").write_bytes(b"stub")

    ad_root = tmp_path / "adapter_repo"
    ad_sub = ad_root / "checkpoint-10"
    ad_sub.mkdir(parents=True)
    (ad_sub / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))
    (ad_sub / "adapter_model.safetensors").write_bytes(b"stub")

    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo_id, **_kw: str(base_dir if repo_id == "caveman-so/caveling-2-mini" else ad_root),
    )
    out_dir = tmp_path / "merged"
    merge_inkling_native_safetensors("caveman-so/caveling-2-mini", ["mszarski/run/checkpoint-10"], str(out_dir))

    assert (out_dir / "tiktoken" / "tokenizer.model").read_text() == "dummy_tiktoken"
    assert (out_dir / "hf_quant_config.json").exists()
    # NVFP4 expert uint8 tensor is preserved untouched (same object & uint8 dtype):
    assert saved["tensors"]["model.llm.layers.0.mlp.experts.0.w1.weight"] is base_st["model.llm.layers.0.mlp.experts.0.w1.weight"]
    # BF16 attention projection receives (B @ A) * (alpha / r) = (2 * 0.25 * 0.5) * 2 = +0.5 -> 1.5:
    assert np.allclose(saved["tensors"]["model.llm.layers.0.attn.wq_du.weight"].arr, np.full((4, 6), 1.5))


def test_retry_predicates_and_v17_synthesizers():
    import random
    from design_edit.checks import grade_checks
    from design_edit.design_system import render_design_system, sample_design_system
    from design_edit.revise import needs_revision_retry, needs_sampling_retry
    from scripts.build_v17_audit_copy import synthesize_pattern_copy_item, synthesize_system_audit_item

    before_dsl = 'frame#n1 "Root" layout=col gap=8\n  text#n2 "Title" text="Hi" size=16'
    prompt = [{"role": "user", "content": f"Design:\n{before_dsl}\n\nRequest: add divider."}]
    ok_t1 = '<|content_thinking|>ok<|end_message|><|message_model|><|content_text|>insert n1 1 rect#n84 "Div" w=80 h=2 fill=#E5E7EB<|end_message|>'
    unclosed = "<|content_thinking|>checking #n1, checking #n2..."
    bad_syntax = '<|content_thinking|>ok<|end_message|><|message_model|><|content_text|>set n999 size=20<|end_message|>'
    inc_t2 = '<|content_thinking|>1px<|end_message|><|message_model|><|content_text|>set n84 h=1<|end_message|>'

    assert not needs_sampling_retry(prompt, ok_t1, require_closed_think=True)
    assert needs_sampling_retry(prompt, unclosed, require_closed_think=True)
    assert needs_sampling_retry(prompt, bad_syntax, require_closed_think=True)

    assert not needs_revision_retry(prompt, ok_t1, inc_t2, require_closed_think=True)
    assert needs_revision_retry(prompt, ok_t1, unclosed, require_closed_think=True)
    assert needs_revision_retry(prompt, ok_t1, bad_syntax, require_closed_think=True)

    ds = sample_design_system(42)
    ds_txt = render_design_system(ds)
    h1, h2, body, small, cap = ds["type"]
    sp0, sp1, sp2 = ds["spacing"][0], ds["spacing"][1], ds["spacing"][2]
    rad = ds["radius"]
    clean_dsl = "\n".join([
        f'frame#n1 "Page" layout=col w=1200 gap={sp2} pad={sp2} fill={ds["page"]}',
        f'  frame#n2 "Sidebar" layout=col w=280 gap={sp1} pad={sp2} radius={rad} fill={ds["surface"]} stroke={ds["border"]}',
        f'    text#n3 "NavTitle" text="Modules" size={h2} weight=600 color={ds["text"]}',
        f'    frame#n4 "Lessons" layout=col gap={sp0}',
        f'      frame#n5 "Row" layout=row gap={sp1} pad={sp1} radius={rad} fill={ds["surface"]} stroke={ds["border"]}',
        f'        text#n6 "Name" text="Intro" size={body} weight=500 color={ds["text"]}',
        f'        text#n7 "Dur" text="10m" size={cap} weight=400 color={ds["text_secondary"]}',
        f'      frame#n8 "Row" layout=row gap={sp1} pad={sp1} radius={rad} fill={ds["surface"]} stroke={ds["border"]}',
        f'        text#n9 "Name" text="Setup" size={body} weight=500 color={ds["text"]}',
        f'        text#n10 "Dur" text="15m" size={cap} weight=400 color={ds["text_secondary"]}',
        f'      frame#n11 "Row" layout=row gap={sp1} pad={sp1} radius={rad} fill={ds["surface"]} stroke={ds["border"]}',
        f'        text#n12 "Name" text="Capstone" size={body} weight=500 color={ds["text"]}',
        f'        text#n13 "Dur" text="25m" size={cap} weight=400 color={ds["text_secondary"]}',
        f'  frame#n20 "Main" layout=col w=800 gap={sp2} pad={sp2} radius={rad} fill={ds["surface"]} stroke={ds["border"]}',
        f'    text#n21 "Heading" text="Course" size={h1} weight=700 color={ds["text"]}',
        f'    text#n22 "Sub" text="Overview" size={body} weight=400 color={ds["text_secondary"]}',
        f'    frame#n23 "Primary Button" layout=row pad={sp1} radius={rad} fill={ds["brand"]}',
        f'      text#n24 "BtnLabel" text="Save" size={small} weight=600 color=#FFFFFF',
    ])
    doc = schema.parse(clean_dsl)
    aud = synthesize_system_audit_item(doc, ds_txt, random.Random(1), item_id="a1", screen_id="s1", scoped=True)
    assert aud is not None and aud["design_system"] == ds_txt
    assert grade_checks(aud["before"], aud["completion"][0]["content"], aud["checks"], aud["allowed"], ds_txt)["pass"]

    cpy = synthesize_pattern_copy_item(doc, ds_txt, random.Random(2), item_id="c1", screen_id="s1")
    assert cpy is not None and cpy["design_system"] == ds_txt
    assert grade_checks(cpy["before"], cpy["completion"][0]["content"], cpy["checks"], cpy["allowed"], ds_txt)["pass"]


def test_v18_syntax_cascade_gguf_and_pattern_copy(tmp_path):
    import json
    import random
    import struct
    from design_edit.checks import grade_checks
    from design_edit.design_system import render_design_system, sample_design_system
    from design_edit.revise import (
        needs_cascade_escalation,
        normalize_patch_syntax,
        repack_normalized_answer,
        resolve_revision,
    )
    from scripts.build_eval_v4 import assign_splits_v4
    from scripts.build_v18_pattern_copy import synthesize_v18_pattern_copy_item
    from scripts.cascade_eval import route_cascade_rows
    from scripts.export_caveling_gguf import GGUF_TO_SAFETENSOR_SUFFIX, patch_gguf_bf16_attention

    # 1. normalize_patch_syntax repairs frame#nX targets, missing n on #108, and indented child inserts
    messy = "\n".join([
        'set text#n2 text="Updated"',
        'move rect#n3 frame#n1 0',
        'insert frame#n4 2 frame#108 "Card" layout=col gap=8',
        '  text#109 "Title" text="Hello" size=14',
        '  frame#n110 "Badge" layout=row pad=4',
        '    text#111 "Tag" text="New" size=12',
    ])
    assert normalize_patch_syntax(messy) == "\n".join([
        'set n2 text="Updated"',
        'move n3 n1 0',
        'insert n4 2 frame#n108 "Card" layout=col gap=8',
        'insert n108 0 text#n109 "Title" text="Hello" size=14',
        'insert n108 1 frame#n110 "Badge" layout=row pad=4',
        'insert n110 0 text#n111 "Tag" text="New" size=12',
    ])
    clean_p = 'insert n1 1 text#n50 "Ok" text="Fine" size=14'
    assert normalize_patch_syntax(clean_p) == clean_p

    wrapped = f"<|content_thinking|>plan<|end_message|><|message_model|><|content_text|>{messy}<|end_message|>"
    repacked = repack_normalized_answer(wrapped, require_closed_think=True)
    assert "<|content_thinking|>plan<|end_message|>" in repacked
    assert "insert n4 2 frame#n108" in repacked

    before_dsl = "\n".join([
        'frame#n1 "Root" layout=col gap=8',
        '  frame#n4 "List" layout=col gap=4',
        '    text#n2 "Title" text="Old" size=14',
        '    text#n5 "Sub" text="Keep" size=12',
        '  rect#n3 "Dot" w=8 h=8 fill=#112233',
    ])
    prompt = [{"role": "user", "content": f"Design:\n{before_dsl}\n\nRequest: update."}]
    rev_resolved = resolve_revision(prompt, clean_p, wrapped, require_closed_think=True)
    assert schema.apply_patch(schema.parse(before_dsl), schema.strip_fences(rev_resolved)) is not None

    # 2. needs_cascade_escalation & route_cascade_rows
    ds = sample_design_system(18)
    ds_txt = render_design_system(ds)
    ok_patch = f'set n2 text="Clean" size={ds["type"][2]} color={ds["text"]}'
    lint_patch = 'set n2 text="OffScale" size=19'
    assert needs_cascade_escalation(before_dsl, ok_patch, ds_text=ds_txt) == (False, "")
    assert needs_cascade_escalation(before_dsl, "", ds_text=ds_txt)[0] is True
    assert needs_cascade_escalation(before_dsl, "set n999 size=14", ds_text=ds_txt)[0] is True
    assert needs_cascade_escalation(before_dsl, lint_patch, ds_text=ds_txt) == (True, "new_lint_issue")
    long_think = f"<think>{' '.join(['step'] * 800)}</think>\n{ok_patch}"
    assert needs_cascade_escalation(before_dsl, long_think, ds_text=ds_txt) == (True, "think_uncertainty")
    drifted_dsl = f'frame#n1 "Root" layout=col gap={ds["spacing"][1]}\n  text#n2 "T" text="Hi" size=19 color={ds["text"]}\n  text#n3 "S" text="Ok" size={ds["type"][2]} color={ds["text"]}'
    partial_audit = f'set n3 text="Updated"'
    assert needs_cascade_escalation(
        drifted_dsl, partial_audit, ds_text=ds_txt, instruction="Do a design-system pass on this screen."
    ) == (True, "audit_remaining_lint")
    sib_dsl = "\n".join([
        f'frame#n1 "List" layout=col gap={ds["spacing"][1]}',
        f'  frame#n2 "Row1" layout=row gap={ds["spacing"][0]} pad={ds["spacing"][1]} radius={ds["radius"]}',
        f'    text#n3 "A" text="One" size={ds["type"][2]} color={ds["text"]}',
        f'  frame#n4 "Row2" layout=row gap={ds["spacing"][0]} pad={ds["spacing"][1]} radius={ds["radius"]}',
        f'    text#n5 "B" text="Two" size={ds["type"][2]} color={ds["text"]}',
    ])
    bad_sib_ins = (
        f'insert n1 2 frame#n20 "Row3" layout=col gap={ds["spacing"][0]} pad={ds["spacing"][1]} radius={ds["radius"]}\n'
        f'insert n20 0 text#n21 "C" text="Three" size={ds["type"][2]} color={ds["text"]}'
    )
    assert needs_cascade_escalation(sib_dsl, bad_sib_ins, ds_text=ds_txt) == (True, "sibling_prop_mismatch")

    ds_rows = [
        {"before": before_dsl, "design_system": ds_txt},
        {"before": before_dsl, "design_system": ds_txt},
        {"before": before_dsl, "design_system": ds_txt},
    ]
    fast_rows = [{"output": ok_patch}, {"output": lint_patch}, {"output": lint_patch}]
    slow_rows = [{"output": lint_patch}, {"output": ok_patch}, {"output": "set n999 size=14"}]
    routed, meta = route_cascade_rows(ds_rows, fast_rows, slow_rows)
    assert meta["n_escalated"] == 2
    assert routed[0]["tier"] == "fast" and routed[0]["output"] == ok_patch
    assert routed[1]["tier"] == "slow" and routed[1]["output"] == ok_patch
    # Row 2: slow raised PatchError while fast only had lint warning -> keeps valid fast patch
    assert routed[2]["tier"] == "fast_kept_on_slow_invalid"

    # 3. Synthetic GGUF v3 + SafeTensors lossless BF16 attention splice test
    def _gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    g_tensors = []
    g_data_chunks = []
    st_hdr = {}
    st_chunks = []
    rel_off = 0
    st_off = 0
    for layer_i in range(2):
        for idx_s, (g_suf, s_suf) in enumerate(GGUF_TO_SAFETENSOR_SUFFIX.items()):
            rows, cols = 4, 6
            nbytes = rows * cols * 2
            old_bytes = bytes([layer_i + 1]) * nbytes
            new_bytes = bytes([100 + layer_i * 10 + idx_s]) * nbytes
            g_tensors.append((f"blk.{layer_i}.{g_suf}", [cols, rows], 30, rel_off))
            g_data_chunks.append(old_bytes)
            rel_off += nbytes
            st_hdr[f"model.llm.layers.{layer_i}.{s_suf}"] = {
                "dtype": "BF16",
                "shape": [rows, cols],
                "data_offsets": [st_off, st_off + nbytes],
            }
            st_chunks.append(new_bytes)
            st_off += nbytes
    # Add one untouched non-attention F32 tensor in GGUF
    sentinel = b"\xaa\xbb\xcc\xdd" * 8
    g_tensors.append(("blk.0.attn_norm.weight", [8], 0, rel_off))
    g_data_chunks.append(sentinel)

    hdr_buf = bytearray(b"GGUF")
    hdr_buf += struct.pack("<IQQ", 3, len(g_tensors), 1)
    hdr_buf += _gguf_str("general.alignment") + struct.pack("<II", 4, 32)
    for name, dims, gtype, roff in g_tensors:
        hdr_buf += _gguf_str(name) + struct.pack("<I", len(dims))
        hdr_buf += struct.pack(f"<{len(dims)}Q", *dims)
        hdr_buf += struct.pack("<IQ", gtype, roff)
    pad_len = ((len(hdr_buf) + 31) // 32) * 32 - len(hdr_buf)
    src_gguf = tmp_path / "base.gguf"
    src_gguf.write_bytes(bytes(hdr_buf) + (b"\x00" * pad_len) + b"".join(g_data_chunks))

    st_json = json.dumps(st_hdr).encode("utf-8")
    st_file = tmp_path / "merged.safetensors"
    st_file.write_bytes(struct.pack("<Q", len(st_json)) + st_json + b"".join(st_chunks))

    dst_gguf = tmp_path / "out.gguf"
    res_g = patch_gguf_bf16_attention(src_gguf, st_file, dst_gguf, expected_layers=2)
    assert res_g["patched_tensors"] == 14
    out_bytes = dst_gguf.read_bytes()
    assert out_bytes.endswith(sentinel)
    assert bytes([100]) * 48 in out_bytes and bytes([116]) * 48 in out_bytes

    # 4. v18 3-regime pattern_copy synthesizer + eval_v4 screen-disjoint split
    h1, h2, body, small, cap = ds["type"]
    sp0, sp1, sp2 = ds["spacing"][0], ds["spacing"][1], ds["spacing"][2]
    rad = ds["radius"]
    cards_dsl = "\n".join([
        f'frame#n1 "Page" layout=col w=1200 gap={sp2} pad={sp2} fill={ds["page"]}',
        f'  frame#n2 "MetricsRow" layout=row gap={sp1}',
    ] + [
        "\n".join([
            f'    frame#n{10 + k*5} "StatCard" layout=col w=180 gap={sp0} pad={sp1} radius={rad} fill={ds["surface"]} stroke={ds["border"]}',
            f'      frame#n{11 + k*5} "Top" layout=row gap={sp0} align=center justify=between',
            f'        rect#n{12 + k*5} "Dot" w=8 h=8 radius=999 fill={ds["brand"]}',
            f'        text#n{13 + k*5} "Label" text="Metric {k}" size={small} weight=500 color={ds["text_secondary"]}',
            f'      text#n{14 + k*5} "Val" text="{100 + k}" size={h2} weight=700 color={ds["text"]}',
        ])
        for k in range(4)
    ])
    cdoc = schema.parse(cards_dsl)
    for mode in ("deep_positional", "off_system_sibling", "equal_width_row"):
        item = synthesize_v18_pattern_copy_item(cdoc, ds_txt, random.Random(18), item_id=f"m_{mode}", screen_id="sc", mode=mode)
        assert item is not None, f"failed mode={mode}"
        assert grade_checks(item["before"], item["completion"][0]["content"], item["checks"], item["allowed"], ds_txt)["pass"]

    fake_v4 = [{"screen_id": f"v4s{i // 4:03d}", "item_id": f"i{i}"} for i in range(40)]
    split_v4 = assign_splits_v4(fake_v4, test_share=0.7)
    dev_screens = {r["screen_id"] for r in split_v4 if r["split"] == "dev"}
    test_screens = {r["screen_id"] for r in split_v4 if r["split"] == "test"}
    assert not (dev_screens & test_screens) and len(test_screens) >= 6

    from scripts.build_eval_v4 import canonicalize_screen_dsl, validate_screen_doc

    messy_screen = "\n".join(
        ['div#root "Page" direction=vertical width="1200px" padding=24px background="#FFF" gap=16']
        + [
            f'    card#dup "Row {k}" layout=horizontal justify=space-between align=middle padding="8,16" border=#E5E7EB rounded=8\n'
            f'        label#dup "Title" text="Item {k}" font_size=14px font_weight=semibold text_color=#111827'
            for k in range(20)
        ]
    )
    doc_m, errs_m = validate_screen_doc(messy_screen)
    assert doc_m is not None and not errs_m
    assert 'justify=between' in canonicalize_screen_dsl(messy_screen)




def test_canonicalize_v4_checks_equivalent_rewrites():
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "scripts"))
    from build_eval_v4 import canonicalize_v4_checks

    checks = [
        {"node": "n5", "prop": "fill", "eq": "#FFF"},
        {"all": [{"node": "n5", "changed": True}, {"node": "n7", "unchanged": True}]},
        {"new_node": {"parent": "n2", "type": "text", "after": "n3"}},
        {"node": "n9", "changed": True},
    ]
    out, allowed = canonicalize_v4_checks(checks, ["n5", "n7", "n9"])
    assert {"node": "n5", "prop": "fill", "eq": "#FFF"} in out
    assert {"node": "n5", "changed": True} not in out  # implied by the prop check on n5
    assert {"node": "n9", "changed": True} in out  # no stricter check: left for the gate to flag
    assert all(c.get("node") != "n7" for c in out) and "n7" not in allowed  # keep-out now enforces it
    nn = next(c for c in out if "new_node" in c)
    assert nn["after"] == "n3" and "after" not in nn["new_node"]


def test_eval_v4_list_patch_is_joined():
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "scripts"))
    from build_eval_v4 import validate_item_deterministic
    from design_edit.schema import parse

    doc = parse("frame#n1 layout=col gap=8\n  text#n2 text=\"Hi\" size=14\n  text#n3 text=\"There\" size=14")
    item = {"kind": "goal", "request": "Make Hi bigger", "reference_patch": ["set n2 size=20"],
            "criteria": ["Nothing unrelated to the request changes."],
            "checks": [{"node": "n2", "prop": "size", "ge": 18}], "allowed": ["n2"],
            "traps": [{"patch": ["set n3 size=20"]}], "notes": "SINGLE: only one target"}
    it, errs = validate_item_deterministic(doc, "", item)
    assert isinstance(it["reference_patch"], str) and "set n2 size=20" in it["reference_patch"]
    assert not any("does not apply" in e for e in errs), errs
    it2, errs2 = validate_item_deterministic(doc, "", {k: v for k, v in item.items() if k != "reference_patch"})
    assert "missing reference_patch" in errs2
