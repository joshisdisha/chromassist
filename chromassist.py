import random
import time

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="ChromAssist", page_icon="🎨", layout="centered")

DIFFICULTY_LEVELS = ["Easy", "Moderate", "Difficult", "Fine"]
DIFFICULTY_DISTANCES = {"Easy": 22, "Moderate": 14, "Difficult": 8, "Fine": 5}
SORT_STEP_DISTANCES = {"Easy": 11, "Moderate": 7, "Difficult": 5, "Fine": 3}
SLIDER_TOLERANCE = {"Easy": 6.0, "Moderate": 4.0, "Difficult": 2.5, "Fine": 1.5}
LIGHTNESS_JITTER = 3.0  # ±L* jitter so brightness cues cannot give away the hue
TRAINING_FORMATS = [
    "Hue Gradient Sorting",
    "Slider Match",
    "4x4 Grid Hunt",
    "Split-Half",
    "Memory Flash",
]
TRAINING_TRIALS = 10  # 2 rounds of all 5 interactive challenges

CONFUSION_PAIRS = {
    "protan": [
        {"name": "Red vs. Dark Olive", "a": [48, 42, 22], "b": [48, -10, 22]},
        {"name": "Crimson vs. Warm Charcoal", "a": [38, 40, 12], "b": [38, 2, 10]},
    ],
    "deutan": [
        {"name": "Muted Green vs. Warm Brown", "a": [56, -24, 24], "b": [56, 18, 24]},
        {"name": "Sage vs. Dusty Pink", "a": [68, -18, 12], "b": [68, 22, 12]},
    ],
    "tritan": [
        {"name": "Blue vs. Teal-Green", "a": [58, -16, -28], "b": [58, -16, 10]},
        {"name": "Soft Yellow vs. Pale Violet", "a": [74, 8, 28], "b": [74, 8, -22]},
    ],
}


# ---------------- COLOUR CONVERSION ----------------

def lab_to_rgb(L, a, b):
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    def inverse_lab(t):
        return t ** 3 if t ** 3 > 0.008856 else (116 * t - 16) / 903.3

    x = 0.95047 * inverse_lab(fx)
    y = inverse_lab(fy)
    z = 1.08883 * inverse_lab(fz)

    r = 3.2406 * x - 1.5372 * y - 0.4986 * z
    g = -0.9689 * x + 1.8758 * y + 0.0415 * z
    blue = 0.0557 * x - 0.2040 * y + 1.0570 * z

    def gamma(c):
        return 12.92 * c if c <= 0.0031308 else 1.055 * (max(c, 0) ** (1 / 2.4)) - 0.055

    return tuple(int(max(0, min(255, round(gamma(c) * 255)))) for c in (r, g, blue))


def is_in_gamut(L, a, b):
    """Return True if the Lab color converts to sRGB without channel clipping."""
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    def inverse_lab(t):
        return t ** 3 if t ** 3 > 0.008856 else (116 * t - 16) / 903.3

    x = 0.95047 * inverse_lab(fx)
    y = inverse_lab(fy)
    z = 1.08883 * inverse_lab(fz)

    r = 3.2406 * x - 1.5372 * y - 0.4986 * z
    g = -0.9689 * x + 1.8758 * y + 0.0415 * z
    blue = 0.0557 * x - 0.2040 * y + 1.0570 * z
    return all(0.0 <= c <= 1.0 for c in (r, g, blue))


def rgb_string(rgb):
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"


def apply_lightness_jitter(lab, jitter=LIGHTNESS_JITTER):
    """Apply a small random L* shift so distractors don't share identical brightness."""
    altered = lab.copy()
    altered[0] = round(max(25.0, min(90.0, altered[0] + random.uniform(-jitter, jitter))), 1)
    return altered


def ensure_distinct_base(axis, distance, max_tries=25, custom_base=None):
    """Pick a base Lab color whose ±offset variants stay inside gamut and produce distinct RGBs."""
    axis_index = 1 if axis == "a*" else 2
    for _ in range(max_tries):
        if custom_base is not None:
            base = [
                custom_base[0] + random.uniform(-2, 2),
                custom_base[1] + random.uniform(-3, 3),
                custom_base[2] + random.uniform(-3, 3),
            ]
        else:
            base = [65.0, float(random.randint(-12, 12)), float(random.randint(-12, 12))]

        plus = base.copy()
        minus = base.copy()
        plus[axis_index] += distance
        minus[axis_index] -= distance

        if is_in_gamut(*base) and is_in_gamut(*plus) and is_in_gamut(*minus):
            rgb_b = lab_to_rgb(*base)
            rgb_p = lab_to_rgb(*plus)
            rgb_m = lab_to_rgb(*minus)
            if len({rgb_b, rgb_p, rgb_m}) == 3:
                return [round(v, 1) for v in base]

    return [65.0, 0.0, 0.0]


# ---------------- ASSESSMENT GENERATORS (MATCHED BEFORE/AFTER) ----------------

def generate_question(axis, test_format, difficulty, base_override=None, sign_override=None):
    distance = DIFFICULTY_DISTANCES[difficulty]
    axis_index = 1 if axis == "a*" else 2
    base = base_override.copy() if base_override is not None else ensure_distinct_base(axis, distance)

    if test_format == "Matching":
        options = [(base.copy(), lab_to_rgb(*base))]
        extra_sign = sign_override if sign_override is not None else random.choice([-1, 1])
        for offset in [-distance, distance, extra_sign * distance * 1.5]:
            altered = base.copy()
            altered[axis_index] += offset
            altered = apply_lightness_jitter(altered, jitter=2.0)
            rgb_opt = lab_to_rgb(*altered)
            if rgb_opt == lab_to_rgb(*base):
                altered[axis_index] += 2 if offset >= 0 else -2
                rgb_opt = lab_to_rgb(*altered)
            options.append((altered, rgb_opt))

        random.shuffle(options)
        labelled_options, option_labs, option_rgbs, answer = [], {}, {}, None
        for i, (lab, rgb) in enumerate(options):
            label = chr(65 + i)
            labelled_options.append((label, rgb))
            option_labs[label] = lab
            option_rgbs[label] = rgb
            if lab == base:
                answer = label

        return {
            "format": "Matching",
            "axis": axis,
            "pattern_tag": "red-green" if axis == "a*" else "blue-yellow",
            "difficulty": difficulty,
            "target": lab_to_rgb(*base),
            "target_lab": base,
            "options": labelled_options,
            "option_labs": option_labs,
            "option_rgbs": option_rgbs,
            "answer": answer,
        }

    odd_index = random.randint(0, 3)
    odd_sign = sign_override if sign_override is not None else random.choice([-1, 1])
    patches, patch_labs, patch_rgbs = [], {}, {}
    for i in range(4):
        altered = base.copy()
        if i == odd_index:
            altered[axis_index] += odd_sign * distance
            altered = apply_lightness_jitter(altered, jitter=1.5)
        else:
            altered = apply_lightness_jitter(altered, jitter=1.5)
        label = chr(65 + i)
        rgb = lab_to_rgb(*altered)
        patches.append((label, rgb))
        patch_labs[label] = altered
        patch_rgbs[label] = rgb

    return {
        "format": "Odd One Out",
        "axis": axis,
        "pattern_tag": "red-green" if axis == "a*" else "blue-yellow",
        "difficulty": difficulty,
        "patches": patches,
        "patch_labs": patch_labs,
        "patch_rgbs": patch_rgbs,
        "answer": chr(65 + odd_index),
    }


def generate_confusion_pair_question(pattern_type, difficulty, pair_index=None):
    pairs = CONFUSION_PAIRS[pattern_type]
    pair = pairs[pair_index % len(pairs)] if pair_index is not None else random.choice(pairs)
    scale = {"Easy": 1.0, "Moderate": 0.72, "Difficult": 0.48, "Fine": 0.3}[difficulty]
    mid = [(pair["a"][i] + pair["b"][i]) / 2 for i in range(3)]
    if random.choice([True, False]):
        target_lab = [round(mid[i] + (pair["a"][i] - mid[i]) * scale, 1) for i in range(3)]
        odd_lab = [round(mid[i] + (pair["b"][i] - mid[i]) * scale, 1) for i in range(3)]
    else:
        target_lab = [round(mid[i] + (pair["b"][i] - mid[i]) * scale, 1) for i in range(3)]
        odd_lab = [round(mid[i] + (pair["a"][i] - mid[i]) * scale, 1) for i in range(3)]

    odd_index = random.randint(0, 3)
    patches, patch_labs, patch_rgbs = [], {}, {}
    for i in range(4):
        lab = odd_lab.copy() if i == odd_index else target_lab.copy()
        lab = apply_lightness_jitter(lab, jitter=1.5)
        label = chr(65 + i)
        rgb = lab_to_rgb(*lab)
        patches.append((label, rgb))
        patch_labs[label] = lab
        patch_rgbs[label] = rgb

    return {
        "format": "Confusion Pair Probe",
        "axis": "b*" if pattern_type == "tritan" else "a*",
        "pattern_tag": pattern_type,
        "pair_name": pair["name"],
        "difficulty": difficulty,
        "patches": patches,
        "patch_labs": patch_labs,
        "patch_rgbs": patch_rgbs,
        "answer": chr(65 + odd_index),
    }


def create_matched_assessments():
    baseline, post = [], []
    for axis in ["a*", "b*"]:
        for test_format in ["Matching", "Odd One Out"]:
            for difficulty in ["Easy", "Moderate", "Difficult"]:
                distance = DIFFICULTY_DISTANCES[difficulty]
                base_pre = ensure_distinct_base(axis, distance)
                ortho_idx = 2 if axis == "a*" else 1
                base_post = base_pre.copy()
                base_post[ortho_idx] = max(-14.0, min(14.0, base_post[ortho_idx] + random.choice([-6.0, 6.0])))
                base_post = ensure_distinct_base(axis, distance, custom_base=base_post)

                sign = random.choice([-1, 1])
                baseline.append(generate_question(axis, test_format, difficulty, base_override=base_pre, sign_override=sign))
                post.append(generate_question(axis, test_format, difficulty, base_override=base_post, sign_override=-sign))

    for idx, pattern in enumerate(["protan", "deutan", "tritan"]):
        baseline.append(generate_confusion_pair_question(pattern, "Moderate", pair_index=idx))
        post.append(generate_confusion_pair_question(pattern, "Moderate", pair_index=idx + 1))

    random.shuffle(baseline)
    random.shuffle(post)
    return baseline, post


# ---------------- LIVE-ADAPTIVE TRAINING GENERATORS ----------------

def pick_next_axis(axis_weights):
    total = axis_weights["a*"] + axis_weights["b*"]
    return "a*" if random.uniform(0, total) < axis_weights["a*"] else "b*"


def generate_training_challenge(axis, challenge_format, difficulty, missed_pairs=None):
    axis_index = 1 if axis == "a*" else 2
    distance = DIFFICULTY_DISTANCES[difficulty]
    source_tag = "red-green" if axis == "a*" else "blue-yellow"

    custom_base = None
    if missed_pairs and random.random() < 0.5:
        matching_tags = [p for p in missed_pairs if (p == "tritan") == (axis == "b*")]
        if matching_tags:
            tag = random.choice(matching_tags)
            pair = random.choice(CONFUSION_PAIRS[tag])
            custom_base = [round((pair["a"][i] + pair["b"][i]) / 2, 1) for i in range(3)]
            source_tag = f"{tag} (targeted)"

    base = ensure_distinct_base(axis, distance, custom_base=custom_base)

    if challenge_format == "Hue Gradient Sorting":
        step = SORT_STEP_DISTANCES[difficulty]
        direction = random.choice([-1, 1])
        ramp_labs = []
        for k in range(5):
            lab = base.copy()
            lab[axis_index] += (k - 2) * step * direction
            ramp_labs.append(lab)
        ramp_rgbs = [lab_to_rgb(*lab) for lab in ramp_labs]

        if len(set(ramp_rgbs)) < 5:
            base = [65.0, 0.0, 0.0]
            ramp_labs = []
            for k in range(5):
                lab = base.copy()
                lab[axis_index] += (k - 2) * max(step, 4) * direction
                ramp_labs.append(lab)
            ramp_rgbs = [lab_to_rgb(*lab) for lab in ramp_labs]

        middle_order = [1, 2, 3]
        while middle_order == [1, 2, 3]:
            random.shuffle(middle_order)

        tile_map = {
            str(d): {"true_pos": pos, "lab": ramp_labs[pos], "rgb": ramp_rgbs[pos]}
            for d, pos in enumerate(middle_order, start=1)
        }
        correct_labels = [
            str(d)
            for target_pos in [1, 2, 3]
            for d, pos in enumerate(middle_order, start=1)
            if pos == target_pos
        ]
        return {
            "format": challenge_format,
            "axis": axis,
            "pattern_tag": source_tag,
            "difficulty": difficulty,
            "start_rgb": ramp_rgbs[0],
            "end_rgb": ramp_rgbs[4],
            "tiles": tile_map,
            "correct_order": correct_labels,
            "target_lab": ramp_labs[2],
            "target_rgb": ramp_rgbs[2],
        }

    if challenge_format == "Slider Match":
        axis_min = max(-45, int(base[axis_index] - 28))
        axis_max = min(45, int(base[axis_index] + 28))
        start_offset = random.choice([-1, 1]) * random.randint(12, 22)
        start_val = max(axis_min, min(axis_max, int(base[axis_index] + start_offset)))
        return {
            "format": challenge_format,
            "axis": axis,
            "pattern_tag": source_tag,
            "difficulty": difficulty,
            "target_lab": base,
            "target_rgb": lab_to_rgb(*base),
            "axis_min": axis_min,
            "axis_max": axis_max,
            "start_val": start_val,
            "tolerance": SLIDER_TOLERANCE[difficulty],
        }

    if challenge_format == "4x4 Grid Hunt":
        odd_index = random.randint(0, 15)
        odd_sign = random.choice([-1, 1])
        tiles = []
        for i in range(16):
            lab = base.copy()
            if i == odd_index:
                lab[axis_index] += odd_sign * distance
            lab = apply_lightness_jitter(lab, jitter=1.5)
            tiles.append({"label": str(i + 1), "lab": lab, "rgb": lab_to_rgb(*lab)})
        return {
            "format": challenge_format,
            "axis": axis,
            "pattern_tag": source_tag,
            "difficulty": difficulty,
            "tiles": tiles,
            "answer": str(odd_index + 1),
            "target_lab": tiles[odd_index]["lab"],
            "target_rgb": tiles[odd_index]["rgb"],
        }

    if challenge_format == "Split-Half":
        is_different = random.choice([True, False])
        right_lab = base.copy()
        if is_different:
            right_lab[axis_index] += random.choice([-1, 1]) * distance
        return {
            "format": challenge_format,
            "axis": axis,
            "pattern_tag": source_tag,
            "difficulty": difficulty,
            "left_lab": base,
            "right_lab": right_lab,
            "left_rgb": lab_to_rgb(*base),
            "right_rgb": lab_to_rgb(*right_lab),
            "answer": "Different" if is_different else "Same",
            "target_lab": right_lab,
            "target_rgb": lab_to_rgb(*right_lab),
        }

    distractor = base.copy()
    distractor[axis_index] += random.choice([-1, 1]) * distance
    options = [
        {"is_target": True, "lab": base, "rgb": lab_to_rgb(*base)},
        {"is_target": False, "lab": distractor, "rgb": lab_to_rgb(*distractor)},
    ]
    random.shuffle(options)
    answer = None
    for idx, opt in enumerate(options):
        opt["label"] = chr(65 + idx)
        if opt["is_target"]:
            answer = opt["label"]
    return {
        "format": challenge_format,
        "axis": axis,
        "pattern_tag": source_tag,
        "difficulty": difficulty,
        "target_lab": base,
        "target_rgb": lab_to_rgb(*base),
        "options": options,
        "answer": answer,
    }


# ---------------- METRICS & SCREENING ----------------

def compute_axis_metrics(results):
    metrics = {}
    for axis in ["a*", "b*"]:
        axis_data = [r for r in results if r["axis"] == axis]
        total = len(axis_data)
        correct_count = sum(r["correct"] for r in axis_data)
        errors = [r for r in axis_data if not r["correct"]]
        idx = 1 if axis == "a*" else 2
        mean_shift = (
            round(
                sum(
                    r["stimulus_data"]["selected_lab"][idx]
                    - r["stimulus_data"]["target_lab"][idx]
                    for r in errors
                ) / len(errors),
                2,
            )
            if errors else 0.0
        )
        metrics[axis] = {
            "correct": correct_count,
            "total": total,
            "accuracy": round(correct_count / total * 100, 1) if total else 0.0,
            "errors": len(errors),
            "mean_shift": mean_shift,
        }
    return metrics


def estimate_screening_profile(results, axis_metrics):
    probe_errors = {
        tag: sum(1 for r in results if r.get("pattern_tag") == tag and not r["correct"])
        for tag in ["protan", "deutan", "tritan"]
    }
    missed_pairs = [tag for tag, count in probe_errors.items() if count > 0]
    acc_a, acc_b = axis_metrics["a*"]["accuracy"], axis_metrics["b*"]["accuracy"]

    if acc_a >= 85 and acc_b >= 85 and not missed_pairs:
        return "Balanced (no strong bias)", missed_pairs
    if acc_b + 10 < acc_a or ("tritan" in missed_pairs and acc_b <= acc_a):
        return "Blue–yellow (tritan-like)", missed_pairs
    if "protan" in missed_pairs and "deutan" not in missed_pairs:
        return "Red–green (protan-like)", missed_pairs
    if "deutan" in missed_pairs and "protan" not in missed_pairs:
        return "Red–green (deutan-like)", missed_pairs
    return "Red–green (general a*)", missed_pairs


def init_training_state(baseline_results):
    metrics = compute_axis_metrics(baseline_results)
    profile, missed_pairs = estimate_screening_profile(baseline_results, metrics)
    acc_a, acc_b = metrics["a*"]["accuracy"], metrics["b*"]["accuracy"]

    w_a = max(1.0, (100.0 - acc_a) / 25.0 + 1.0)
    w_b = max(1.0, (100.0 - acc_b) / 25.0 + 1.0)
    axis_weights = {"a*": round(w_a, 2), "b*": round(w_b, 2)}

    if acc_a < 50 or acc_b < 50:
        start_level = 0
    elif acc_a >= 85 and acc_b >= 85:
        start_level = 2
    else:
        start_level = 1

    round1, round2 = TRAINING_FORMATS.copy(), TRAINING_FORMATS.copy()
    random.shuffle(round1)
    random.shuffle(round2)

    st.session_state.training_plan = {
        "profile": profile,
        "missed_pairs": missed_pairs,
        "format_pool": round1 + round2,
    }
    st.session_state.axis_weights = axis_weights
    st.session_state.training_index = 0
    st.session_state.training_level_idx = start_level
    st.session_state.training_streak = 0
    st.session_state.training_results = []
    st.session_state.training_feedback = None
    st.session_state.memory_revealed = False
    first_axis = pick_next_axis(axis_weights)
    st.session_state.training_current_question = generate_training_challenge(
        first_axis, round1[0], DIFFICULTY_LEVELS[start_level], missed_pairs
    )


def render_pill_bar(pills):
    """Render sleek horizontal pill badges above a card."""
    items = "".join(
        f'<span class="pill {"pill-accent" if accent else ""}">{text}</span>'
        for text, accent in pills
    )
    st.markdown(f'<div class="pill-row">{items}</div>', unsafe_allow_html=True)


def render_clickable_assessment_card(question, key_prefix):
    """Render swatches with direct one-tap pill buttons right underneath each swatch."""
    chosen = None
    st.markdown('<div class="question-card">', unsafe_allow_html=True)
    if question["format"] == "Matching":
        st.markdown('<div class="card-title">Match the reference swatch</div>', unsafe_allow_html=True)
        st.markdown('<div class="swatch-label">Reference</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="swatch swatch-ref" style="background:{rgb_string(question["target"])};"></div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for col, (label, colour) in zip(cols, question["options"]):
            with col:
                st.markdown(f'<div class="swatch swatch-hover" style="background:{rgb_string(colour)};"></div>', unsafe_allow_html=True)
                if st.button(f"Pick {label}", key=f"{key_prefix}_{label}", use_container_width=True):
                    chosen = label
    else:
        if question["format"] == "Confusion Pair Probe":
            st.markdown(f'<div class="probe-tag">{question["pair_name"]}</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Tap the odd one out</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for col, (label, colour) in zip(cols, question["patches"]):
            with col:
                st.markdown(f'<div class="swatch swatch-hover" style="background:{rgb_string(colour)};"></div>', unsafe_allow_html=True)
                if st.button(f"Pick {label}", key=f"{key_prefix}_{label}", use_container_width=True):
                    chosen = label
    st.markdown("</div>", unsafe_allow_html=True)
    return chosen


def extract_assessment_stimulus(question, selected):
    if question["format"] == "Matching":
        return {
            "target_lab": question["target_lab"],
            "target_rgb": question["target"],
            "selected_lab": question["option_labs"][selected],
            "selected_rgb": question["option_rgbs"][selected],
        }
    return {
        "target_lab": question["patch_labs"][question["answer"]],
        "target_rgb": question["patch_rgbs"][question["answer"]],
        "selected_lab": question["patch_labs"][selected],
        "selected_rgb": question["patch_rgbs"][selected],
    }


def record_training_outcome(question, correct, selected_label, answer_label, stimulus_data, extra_note=""):
    response_time = round(time.time() - st.session_state.question_start, 2)
    old_idx = st.session_state.training_level_idx
    new_idx = old_idx
    axis = question["axis"]

    if correct:
        st.session_state.axis_weights[axis] = max(1.0, round(st.session_state.axis_weights[axis] - 0.5, 2))
        st.session_state.training_streak += 1
        if st.session_state.training_streak >= 2 and old_idx < len(DIFFICULTY_LEVELS) - 1:
            new_idx = old_idx + 1
            st.session_state.training_streak = 0
            note = f"Level up → {DIFFICULTY_LEVELS[new_idx]}"
        else:
            note = "Nice!"
    else:
        st.session_state.axis_weights[axis] = min(6.0, round(st.session_state.axis_weights[axis] + 1.5, 2))
        st.session_state.training_streak = 0
        if old_idx > 0:
            new_idx = old_idx - 1
            note = f"Adjusted → {DIFFICULTY_LEVELS[new_idx]}"
        else:
            note = "We'll practice this shade again."

    st.session_state.training_level_idx = new_idx
    st.session_state.training_results.append({
        "phase": "Training",
        "number": st.session_state.training_index + 1,
        "format": question["format"],
        "axis": axis,
        "pattern_tag": question.get("pattern_tag", ""),
        "difficulty": question["difficulty"],
        "difficulty_rank": old_idx + 1,
        "selected": str(selected_label),
        "answer": str(answer_label),
        "correct": bool(correct),
        "time": response_time,
        "stimulus_data": stimulus_data,
    })

    st.session_state.training_feedback = {
        "correct": bool(correct),
        "selected": str(selected_label),
        "answer": str(answer_label),
        "note": note,
        "extra_note": extra_note,
        "stimulus_data": stimulus_data,
    }


def render_browser_memory_flash(rgb, duration_ms=1500):
    """Pure browser-side CSS/JS flash — zero Streamlit server sleep."""
    color_css = rgb_string(rgb)
    html = f"""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;font-family:'Plus Jakarta Sans',sans-serif;">
      <div id="flash-box" style="width:100%;max-width:440px;height:155px;border-radius:16px;background:{color_css};border:3px solid #ffffff;box-shadow:0 6px 20px rgba(15,23,42,0.12);transition:all 0.2s ease;"></div>
      <div id="flash-msg" style="margin-top:10px;color:#475569;font-size:14px;font-weight:500;">Memorise this shade...</div>
    </div>
    <script>
      setTimeout(() => {{
        const box = document.getElementById('flash-box');
        const msg = document.getElementById('flash-msg');
        if (box) {{
          box.style.background = '#e2e8f0';
          box.style.opacity = '0.7';
        }}
        if (msg) {{
          msg.textContent = 'Hidden! Click "I\'m ready" below.';
        }}
      }}, {duration_ms});
    </script>
    """
    components.html(html, height=205)


def reset_session():
    for key in list(st.session_state.keys()):
        del st.session_state[key]


# ---------------- SESSION STATE ----------------

defaults = {
    "stage": "home",
    "participant_id": "",
    "baseline_questions": [],
    "baseline_index": 0,
    "baseline_results": [],
    "training_plan": None,
    "axis_weights": {"a*": 2.0, "b*": 2.0},
    "training_index": 0,
    "training_level_idx": 1,
    "training_streak": 0,
    "training_current_question": None,
    "training_feedback": None,
    "training_results": [],
    "memory_revealed": False,
    "post_questions": [],
    "post_index": 0,
    "post_results": [],
    "question_start": None,
    "feedback_submitted": False,
    "user_feedback": {"fun_challenge": "", "hard_challenge": "", "comment": ""},
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- STYLING (MODERN, COLOUR-NEUTRAL) ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(255,255,255,0.95) 0%, rgba(243,244,248,0) 42%),
        radial-gradient(circle at 88% 90%, rgba(255,255,255,0.9) 0%, rgba(243,244,248,0) 40%),
        #f3f4f8;
}

.block-container {
    max-width: 760px !important;
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
}

/* Hero header */
.hero-wrap {
    text-align: center;
    padding: 20px 10px 10px 10px;
}
.hero-badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    background: #eef2ff;
    color: #4338ca;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 12px;
    border: 1px solid #e0e7ff;
}
.main-title {
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
    line-height: 1.1;
}
.subtitle {
    color: #64748b;
    font-size: 16.5px;
    font-weight: 500;
    margin-bottom: 18px;
}
.step-row {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 22px;
}
.step-pill {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    color: #334155;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
    box-shadow: 0 2px 6px rgba(15,23,42,0.04);
}
.step-arrow {
    color: #94a3b8;
    font-weight: 700;
    font-size: 14px;
}
.tip-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #6366f1;
    border-radius: 14px;
    padding: 12px 16px;
    font-size: 13.5px;
    color: #475569;
    margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(15,23,42,0.03);
}

/* Status pills above cards */
.pill-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
    margin: 10px 0 12px 0;
}
.pill {
    display: inline-flex;
    align-items: center;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    background: #ffffff;
    color: #475569;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04);
}
.pill-accent {
    background: #eef2ff;
    color: #4338ca;
    border-color: #c7d2fe;
}

/* Main cards (strictly neutral white so swatches stay accurate) */
.question-card {
    background: #ffffff;
    padding: 26px;
    border-radius: 20px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.055);
    margin-bottom: 16px;
}
.card-title {
    font-size: 20px;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 12px;
    letter-spacing: -0.015em;
}
.swatch-label {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    margin-bottom: 4px;
}
.probe-tag {
    display: inline-block;
    font-size: 11.5px;
    font-weight: 600;
    color: #475569;
    background: #f1f5f9;
    border-radius: 999px;
    padding: 3px 10px;
    margin-bottom: 8px;
}

/* Swatches */
.swatch {
    height: 116px;
    border-radius: 14px;
    border: 3px solid #ffffff;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
    margin: 6px 0 10px 0;
    transition: transform 0.16s ease, box-shadow 0.16s ease;
}
.swatch-ref {
    height: 92px;
    margin-bottom: 16px;
}
.swatch-hover:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(15, 23, 42, 0.16);
}
.mini-swatch {
    height: 62px;
    border-radius: 12px;
    border: 3px solid #ffffff;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.11);
    margin: 6px 0 10px 0;
}
.grid-tile {
    height: 68px;
    border-radius: 12px;
    border: 2px solid #ffffff;
    box-shadow: 0 3px 8px rgba(15, 23, 42, 0.10);
    margin-bottom: 6px;
    transition: transform 0.14s ease;
}
.grid-tile:hover {
    transform: translateY(-2px);
}
.split-box {
    display: flex;
    height: 195px;
    border-radius: 16px;
    overflow: hidden;
    border: 3px solid #ffffff;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.13);
    margin: 14px auto 18px auto;
    max-width: 460px;
}
.split-half { width: 50%; height: 100%; }

/* Snapshot & result cards */
.snapshot-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 14px 0 16px 0;
}
.stat-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 16px;
    text-align: center;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
}
.stat-label {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    margin-bottom: 6px;
}
.stat-value {
    font-size: 30px;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.02em;
}
.result-hero {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 20px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.06);
    margin-bottom: 18px;
}
.delta-pill {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 14px;
    font-weight: 700;
    margin-top: 8px;
}
.delta-up { background: #dcfce7; color: #166534; }
.delta-flat { background: #e0e7ff; color: #3730a3; }
.delta-down { background: #fef3c7; color: #92400e; }

/* Feedback banners */
.fb-banner {
    border-radius: 14px;
    padding: 12px 16px;
    font-size: 14.5px;
    font-weight: 600;
    margin-bottom: 14px;
}
.fb-good {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    color: #166534;
}
.fb-miss {
    background: #fef2f2;
    border: 1px solid #fecaca;
    color: #991b1b;
}

/* Progress bar polish */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #6366f1 0%, #4338ca 100%) !important;
    border-radius: 999px !important;
}
.stProgress > div > div {
    height: 10px !important;
    border-radius: 999px !important;
    background-color: #e2e8f0 !important;
}

/* Pill buttons */
.stButton > button {
    border-radius: 999px !important;
    font-weight: 600 !important;
    border: 1px solid #d1d5db !important;
    padding: 0.48rem 1rem !important;
    transition: all 0.16s ease !important;
}
.stButton > button:hover {
    border-color: #4f46e5 !important;
    color: #4338ca !important;
    background-color: #eef2ff !important;
    transform: translateY(-1px);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25) !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #4338ca 0%, #3730a3 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.32) !important;
}

/* Input field */
.stTextInput input {
    border-radius: 12px !important;
    border: 1px solid #cbd5e1 !important;
    padding: 0.6rem 0.9rem !important;
    background-color: #ffffff !important;
}
.stTextInput input:focus {
    border-color: #4f46e5 !important;
    box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.15) !important;
}

/* Mobile responsiveness */
@media (max-width: 640px) {
    .main-title { font-size: 34px; }
    .snapshot-grid { grid-template-columns: 1fr; }
    .question-card { padding: 18px; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HOME
# =========================================================

if st.session_state.stage == "home":
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-badge">Perceptual Colour Prototype</div>
        <div class="main-title">ChromAssist 🎨</div>
        <div class="subtitle">See how well adaptive mini-challenges sharpen your colour distinction.</div>
        <div class="step-row">
            <span class="step-pill">1. Screen</span>
            <span class="step-arrow">→</span>
            <span class="step-pill">2. Play 5 Challenges</span>
            <span class="step-arrow">→</span>
            <span class="step-pill">3. Compare</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="question-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="tip-box"><strong>Quick tip:</strong> Turn off Night Shift / Eye Comfort and bump screen brightness up for accurate colours.</div>',
        unsafe_allow_html=True,
    )
    participant_id = st.text_input("Participant ID or Nickname", placeholder="e.g. P001 or Alex")
    if st.button("Start assessment", type="primary", use_container_width=True):
        if not participant_id.strip():
            st.warning("Enter an ID or nickname first.")
        else:
            base_qs, post_qs = create_matched_assessments()
            st.session_state.participant_id = participant_id.strip()
            st.session_state.baseline_questions = base_qs
            st.session_state.post_questions = post_qs
            st.session_state.baseline_index = 0
            st.session_state.baseline_results = []
            st.session_state.stage = "baseline"
            st.session_state.question_start = time.time()
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Experimental educational prototype — not a medical or clinical diagnosis.")


# =========================================================
# BASELINE (15 ITEMS — ONE-TAP SWATCH BUTTONS)
# =========================================================

elif st.session_state.stage == "baseline":
    questions = st.session_state.baseline_questions
    index = st.session_state.baseline_index
    question = questions[index]

    st.progress((index + 1) / len(questions))
    render_pill_bar([
        ("Part 1 · Baseline", True),
        (f"{index + 1} / {len(questions)}", False),
        (question["format"], False),
    ])

    selected = render_clickable_assessment_card(question, f"base_{index}")
    if selected is not None:
        st.session_state.baseline_results.append({
            "phase": "Baseline",
            "number": index + 1,
            "format": question["format"],
            "axis": question["axis"],
            "pattern_tag": question.get("pattern_tag", ""),
            "difficulty": question["difficulty"],
            "selected": selected,
            "answer": question["answer"],
            "correct": selected == question["answer"],
            "time": round(time.time() - st.session_state.question_start, 2),
            "stimulus_data": extract_assessment_stimulus(question, selected),
        })
        if index + 1 < len(questions):
            st.session_state.baseline_index += 1
            st.session_state.question_start = time.time()
        else:
            st.session_state.stage = "analysis"
        st.rerun()


# =========================================================
# QUICK SCREENING SNAPSHOT
# =========================================================

elif st.session_state.stage == "analysis":
    results = st.session_state.baseline_results
    axis_metrics = compute_axis_metrics(results)
    profile, _ = estimate_screening_profile(results, axis_metrics)
    score = sum(r["correct"] for r in results)

    render_pill_bar([("Baseline complete", True), (st.session_state.participant_id, False)])
    st.markdown(f"""
    <div class="result-hero">
        <div class="stat-label">Estimated pattern (non-clinical)</div>
        <div style="font-size:22px;font-weight:800;color:#1e1b4b;margin-top:4px;">{profile}</div>
        <div class="snapshot-grid" style="margin-top:18px;margin-bottom:4px;">
            <div class="stat-card">
                <div class="stat-label">Score</div>
                <div class="stat-value">{score}/{len(results)}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Red–Green (a*)</div>
                <div class="stat-value">{axis_metrics['a*']['accuracy']:.0f}%</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Blue–Yellow (b*)</div>
                <div class="stat-value">{axis_metrics['b*']['accuracy']:.0f}%</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("Next up: 10 interactive challenges that adapt live to what you miss.")
    if st.button("Start 5 interactive challenges", type="primary", use_container_width=True):
        init_training_state(results)
        st.session_state.stage = "training"
        st.session_state.question_start = time.time()
        st.rerun()


# =========================================================
# ADAPTIVE INTERACTIVE CHALLENGES (10 TRIALS)
# =========================================================

elif st.session_state.stage == "training":
    plan = st.session_state.training_plan
    index = st.session_state.training_index
    question = st.session_state.training_current_question
    level_name = DIFFICULTY_LEVELS[st.session_state.training_level_idx]
    fmt = question["format"]

    st.progress((index + 1) / TRAINING_TRIALS)
    pills = [
        (f"Challenge {index + 1} / {TRAINING_TRIALS}", True),
        (fmt, False),
        (level_name, False),
    ]
    if st.session_state.training_streak > 0:
        pills.append((f"Streak: {st.session_state.training_streak}", False))
    render_pill_bar(pills)

    st.markdown('<div class="question-card">', unsafe_allow_html=True)

    if st.session_state.training_feedback is None:
        if fmt == "Hue Gradient Sorting":
            st.markdown('<div class="card-title">Sort the middle 3 tiles (Start → End)</div>', unsafe_allow_html=True)
            cols = st.columns(5)
            with cols[0]:
                st.markdown('<div class="swatch-label">Start</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="swatch" style="background:{rgb_string(question["start_rgb"])};"></div>', unsafe_allow_html=True)
            for idx_mid, tile_label in enumerate(["1", "2", "3"], start=1):
                with cols[idx_mid]:
                    st.markdown(f'<div class="swatch-label">Tile {tile_label}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="swatch swatch-hover" style="background:{rgb_string(question["tiles"][tile_label]["rgb"])};"></div>', unsafe_allow_html=True)
            with cols[4]:
                st.markdown('<div class="swatch-label">End</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="swatch" style="background:{rgb_string(question["end_rgb"])};"></div>', unsafe_allow_html=True)

            s1, s2, s3 = st.columns(3)
            pos1 = s1.selectbox("1st", ["1", "2", "3"], index=0, key=f"s1_{index}")
            pos2 = s2.selectbox("2nd", ["1", "2", "3"], index=1, key=f"s2_{index}")
            pos3 = s3.selectbox("3rd", ["1", "2", "3"], index=2, key=f"s3_{index}")
            chosen = [pos1, pos2, pos3]

            if st.button("Check order", type="primary", use_container_width=True, disabled=len(set(chosen)) < 3):
                mid_tile = question["tiles"][pos2]
                stim = {
                    "target_lab": question["target_lab"],
                    "target_rgb": question["target_rgb"],
                    "selected_lab": mid_tile["lab"],
                    "selected_rgb": mid_tile["rgb"],
                }
                record_training_outcome(
                    question,
                    chosen == question["correct_order"],
                    " → ".join(chosen),
                    " → ".join(question["correct_order"]),
                    stim,
                    extra_note=f"Order: {' → '.join(question['correct_order'])}.",
                )
                st.rerun()

        elif fmt == "Slider Match":
            axis_label = "Green ↔ Red" if question["axis"] == "a*" else "Blue ↔ Yellow"
            st.markdown(f'<div class="card-title">Tune the colour ({axis_label})</div>', unsafe_allow_html=True)
            axis_idx = 1 if question["axis"] == "a*" else 2
            val = st.slider(
                axis_label,
                min_value=question["axis_min"],
                max_value=question["axis_max"],
                value=question["start_val"],
                key=f"slider_{index}",
            )
            current_lab = question["target_lab"].copy()
            current_lab[axis_idx] = val
            current_rgb = lab_to_rgb(*current_lab)

            c_l, c_r = st.columns(2)
            with c_l:
                st.markdown('<div class="swatch-label">Target</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="swatch" style="height:132px;background:{rgb_string(question["target_rgb"])};"></div>', unsafe_allow_html=True)
            with c_r:
                st.markdown('<div class="swatch-label">Yours</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="swatch" style="height:132px;background:{rgb_string(current_rgb)};"></div>', unsafe_allow_html=True)

            if st.button("Lock in match", type="primary", use_container_width=True):
                err = round(abs(val - question["target_lab"][axis_idx]), 2)
                stim = {
                    "target_lab": question["target_lab"],
                    "target_rgb": question["target_rgb"],
                    "selected_lab": current_lab,
                    "selected_rgb": current_rgb,
                }
                record_training_outcome(
                    question,
                    err <= question["tolerance"],
                    f"{val:.1f}",
                    f"{question['target_lab'][axis_idx]:.1f}",
                    stim,
                    extra_note=f"Off by {err:.1f} (goal ≤ {question['tolerance']}).",
                )
                st.rerun()

        elif fmt == "4x4 Grid Hunt":
            st.markdown('<div class="card-title">Tap the different tile</div>', unsafe_allow_html=True)
            for row in range(4):
                cols = st.columns(4)
                for col_idx in range(4):
                    tile = question["tiles"][row * 4 + col_idx]
                    with cols[col_idx]:
                        st.markdown(f'<div class="grid-tile" style="background:{rgb_string(tile["rgb"])};"></div>', unsafe_allow_html=True)
                        if st.button(tile["label"], key=f"g_{index}_{tile['label']}", use_container_width=True):
                            stim = {
                                "target_lab": question["target_lab"],
                                "target_rgb": question["target_rgb"],
                                "selected_lab": tile["lab"],
                                "selected_rgb": tile["rgb"],
                            }
                            record_training_outcome(question, tile["label"] == question["answer"], tile["label"], question["answer"], stim)
                            st.rerun()

        elif fmt == "Split-Half":
            st.markdown('<div class="card-title">Same or different?</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="split-box">'
                f'<div class="split-half" style="background:{rgb_string(question["left_rgb"])};"></div>'
                f'<div class="split-half" style="background:{rgb_string(question["right_rgb"])};"></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Same", use_container_width=True, key=f"same_{index}"):
                    stim = {
                        "target_lab": question["right_lab"],
                        "target_rgb": question["right_rgb"],
                        "selected_lab": question["left_lab"],
                        "selected_rgb": question["left_rgb"],
                    }
                    record_training_outcome(question, question["answer"] == "Same", "Same", question["answer"], stim)
                    st.rerun()
            with b2:
                if st.button("Different", use_container_width=True, type="primary", key=f"diff_{index}"):
                    stim = {
                        "target_lab": question["right_lab"],
                        "target_rgb": question["right_rgb"],
                        "selected_lab": question["right_lab"],
                        "selected_rgb": question["right_rgb"],
                    }
                    record_training_outcome(question, question["answer"] == "Different", "Different", question["answer"], stim)
                    st.rerun()

        else:  # Memory Flash
            st.markdown('<div class="card-title">Memory flash</div>', unsafe_allow_html=True)
            if not st.session_state.memory_revealed:
                render_browser_memory_flash(question["target_rgb"], duration_ms=1500)
                if st.button("I'm ready — show choices", type="primary", use_container_width=True, key=f"mem_ready_{index}"):
                    st.session_state.memory_revealed = True
                    st.session_state.question_start = time.time()
                    st.rerun()
            else:
                st.caption("Which one did you see?")
                cols = st.columns(2)
                for col, opt in zip(cols, question["options"]):
                    with col:
                        st.markdown(f'<div class="swatch swatch-hover" style="height:135px;background:{rgb_string(opt["rgb"])};"></div>', unsafe_allow_html=True)
                        if st.button(f"Pick {opt['label']}", use_container_width=True, key=f"mem_{index}_{opt['label']}"):
                            stim = {
                                "target_lab": question["target_lab"],
                                "target_rgb": question["target_rgb"],
                                "selected_lab": opt["lab"],
                                "selected_rgb": opt["rgb"],
                            }
                            record_training_outcome(question, opt["label"] == question["answer"], opt["label"], question["answer"], stim)
                            st.rerun()

    else:
        fb = st.session_state.training_feedback
        stim = fb["stimulus_data"]
        if fb["correct"]:
            st.markdown(
                f'<div class="fb-banner fb-good">Correct — {fb["note"]} {fb["extra_note"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="fb-banner fb-miss">Missed (picked {fb["selected"]}, answer {fb["answer"]}) — {fb["note"]} {fb["extra_note"]}</div>',
                unsafe_allow_html=True,
            )

        s1, s2 = st.columns(2)
        with s1:
            st.markdown('<div class="swatch-label">Target</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="mini-swatch" style="background:{rgb_string(stim["target_rgb"])};"></div>', unsafe_allow_html=True)
        with s2:
            st.markdown('<div class="swatch-label">Yours</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="mini-swatch" style="background:{rgb_string(stim["selected_rgb"])};"></div>', unsafe_allow_html=True)

        next_label = "Next challenge" if index + 1 < TRAINING_TRIALS else "Start final check"
        if st.button(next_label, type="primary", use_container_width=True):
            st.session_state.training_feedback = None
            st.session_state.memory_revealed = False
            if index + 1 < TRAINING_TRIALS:
                next_idx = index + 1
                st.session_state.training_index = next_idx
                next_axis = pick_next_axis(st.session_state.axis_weights)
                next_fmt = plan["format_pool"][next_idx]
                next_diff = DIFFICULTY_LEVELS[st.session_state.training_level_idx]
                st.session_state.training_current_question = generate_training_challenge(
                    next_axis, next_fmt, next_diff, plan["missed_pairs"]
                )
                st.session_state.question_start = time.time()
            else:
                st.session_state.post_index = 0
                st.session_state.post_results = []
                st.session_state.stage = "post_assessment"
                st.session_state.question_start = time.time()
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# POST-TRAINING CHECK (15 MATCHED ITEMS — ONE-TAP BUTTONS)
# =========================================================

elif st.session_state.stage == "post_assessment":
    questions = st.session_state.post_questions
    index = st.session_state.post_index
    question = questions[index]

    st.progress((index + 1) / len(questions))
    render_pill_bar([
        ("Part 3 · Final Check", True),
        (f"{index + 1} / {len(questions)}", False),
        (question["format"], False),
    ])

    selected = render_clickable_assessment_card(question, f"post_{index}")
    if selected is not None:
        st.session_state.post_results.append({
            "phase": "Post-Training",
            "number": index + 1,
            "format": question["format"],
            "axis": question["axis"],
            "pattern_tag": question.get("pattern_tag", ""),
            "difficulty": question["difficulty"],
            "selected": selected,
            "answer": question["answer"],
            "correct": selected == question["answer"],
            "time": round(time.time() - st.session_state.question_start, 2),
            "stimulus_data": extract_assessment_stimulus(question, selected),
        })
        if index + 1 < len(questions):
            st.session_state.post_index += 1
            st.session_state.question_start = time.time()
        else:
            st.session_state.stage = "report"
        st.rerun()


# =========================================================
# SIMPLE 10-SECOND REPORT + QUICK FEEDBACK
# =========================================================

elif st.session_state.stage == "report":
    safe_id = st.session_state.participant_id.replace(" ", "_")
    base_res = st.session_state.baseline_results
    train_res = st.session_state.training_results
    post_res = st.session_state.post_results

    base_acc = round(sum(r["correct"] for r in base_res) / len(base_res) * 100, 1)
    post_acc = round(sum(r["correct"] for r in post_res) / len(post_res) * 100, 1)
    delta = round(post_acc - base_acc, 1)

    base_metrics = compute_axis_metrics(base_res)
    post_metrics = compute_axis_metrics(post_res)

    if delta > 0:
        delta_cls, delta_msg = "delta-up", f"Up {delta:.0f}% after the challenges — nice improvement!"
    elif delta == 0:
        delta_cls, delta_msg = "delta-flat", "Same score before and after."
    else:
        delta_cls, delta_msg = "delta-down", f"Down {abs(delta):.0f}% on the final check — tough batch of shades."

    render_pill_bar([("Your Result", True), (st.session_state.participant_id, False)])
    st.markdown(f"""
    <div class="result-hero">
        <div class="snapshot-grid" style="margin-top:0;margin-bottom:8px;">
            <div class="stat-card">
                <div class="stat-label">Before</div>
                <div class="stat-value">{base_acc:.0f}%</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">After</div>
                <div class="stat-value" style="color:#4338ca;">{post_acc:.0f}%</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Change</div>
                <div class="stat-value">{delta:+.0f}%</div>
            </div>
        </div>
        <div class="delta-pill {delta_cls}">{delta_msg}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="question-card">', unsafe_allow_html=True)
    comparison_df = pd.DataFrame([
        {"Dimension": "Red–Green (a*)", "Phase": "Before", "Accuracy": base_metrics["a*"]["accuracy"]},
        {"Dimension": "Red–Green (a*)", "Phase": "After", "Accuracy": post_metrics["a*"]["accuracy"]},
        {"Dimension": "Blue–Yellow (b*)", "Phase": "Before", "Accuracy": base_metrics["b*"]["accuracy"]},
        {"Dimension": "Blue–Yellow (b*)", "Phase": "After", "Accuracy": post_metrics["b*"]["accuracy"]},
    ])
    fig = px.bar(
        comparison_df,
        x="Dimension",
        y="Accuracy",
        color="Phase",
        barmode="group",
        text="Accuracy",
        range_y=[0, 108],
        color_discrete_map={"Before": "#cbd5e1", "After": "#4f46e5"},
    )
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis_title="Accuracy (%)",
        xaxis_title="",
        margin=dict(t=16, b=16, l=16, r=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=""),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Surface-level discrimination check only — not a medical diagnosis.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Quick 1-tap feedback widget
    st.markdown('<div class="question-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Quick feedback (optional)</div>', unsafe_allow_html=True)
    if not st.session_state.feedback_submitted:
        fc1, fc2 = st.columns(2)
        fun_pick = fc1.selectbox("Most fun challenge?", ["—"] + TRAINING_FORMATS, key="fb_fun")
        hard_pick = fc2.selectbox("Hardest challenge?", ["—"] + TRAINING_FORMATS, key="fb_hard")
        comment = st.text_input("Anything we should tweak?", placeholder="e.g. make grid bigger on phone", key="fb_comment")
        if st.button("Save feedback", use_container_width=True):
            st.session_state.user_feedback = {
                "fun_challenge": "" if fun_pick == "—" else fun_pick,
                "hard_challenge": "" if hard_pick == "—" else hard_pick,
                "comment": comment.strip(),
            }
            st.session_state.feedback_submitted = True
            st.rerun()
    else:
        st.markdown('<div class="fb-banner fb-good" style="margin-bottom:0;">Thanks! Your feedback is included in the exported CSV.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Show full data / Export CSV"):
        fb = st.session_state.user_feedback
        summary_df = pd.DataFrame([
            {
                "Dimension": "a* (Red–Green)",
                "Before (%)": base_metrics["a*"]["accuracy"],
                "After (%)": post_metrics["a*"]["accuracy"],
                "Change (%)": round(post_metrics["a*"]["accuracy"] - base_metrics["a*"]["accuracy"], 1),
                "Before Errors": base_metrics["a*"]["errors"],
                "After Errors": post_metrics["a*"]["errors"],
                "Before Mean Shift": base_metrics["a*"]["mean_shift"],
                "After Mean Shift": post_metrics["a*"]["mean_shift"],
                "Most Fun": fb["fun_challenge"],
                "Hardest": fb["hard_challenge"],
                "Comment": fb["comment"],
            },
            {
                "Dimension": "b* (Blue–Yellow)",
                "Before (%)": base_metrics["b*"]["accuracy"],
                "After (%)": post_metrics["b*"]["accuracy"],
                "Change (%)": round(post_metrics["b*"]["accuracy"] - base_metrics["b*"]["accuracy"], 1),
                "Before Errors": base_metrics["b*"]["errors"],
                "After Errors": post_metrics["b*"]["errors"],
                "Before Mean Shift": base_metrics["b*"]["mean_shift"],
                "After Mean Shift": post_metrics["b*"]["mean_shift"],
                "Most Fun": fb["fun_challenge"],
                "Hardest": fb["hard_challenge"],
                "Comment": fb["comment"],
            },
        ])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        train_df = pd.DataFrame([
            {
                "Trial": r["number"],
                "Challenge": r["format"],
                "Axis": r["axis"],
                "Tag": r.get("pattern_tag", ""),
                "Difficulty": r["difficulty"],
                "Correct": r["correct"],
                "Time (s)": r["time"],
            }
            for r in train_res
        ])
        st.dataframe(train_df, use_container_width=True, hide_index=True)

        all_trials_df = pd.DataFrame([
            {
                "Participant": st.session_state.participant_id,
                "Phase": r["phase"],
                "Question": r["number"],
                "Format": r["format"],
                "Dimension": r["axis"],
                "Pattern Tag": r.get("pattern_tag", ""),
                "Difficulty": r["difficulty"],
                "Selected": r["selected"],
                "Correct Option": r["answer"],
                "Correct": r["correct"],
                "Time (s)": r["time"],
                "Target RGB": str(r["stimulus_data"]["target_rgb"]),
                "Selected RGB": str(r["stimulus_data"]["selected_rgb"]),
            }
            for r in (base_res + train_res + post_res)
        ])

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download summary CSV",
            summary_df.to_csv(index=False),
            file_name=f"chromassist_{safe_id}_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d2.download_button(
            "Download all trials CSV",
            all_trials_df.to_csv(index=False),
            file_name=f"chromassist_{safe_id}_all_trials.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if st.button("Take again / New participant", type="primary", use_container_width=True):
        reset_session()
        st.rerun()
