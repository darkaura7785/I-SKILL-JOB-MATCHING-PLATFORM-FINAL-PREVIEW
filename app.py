"""
Skill-to-Job Matching Platform — v2
====================================
AI-Powered Career Recommendation Engine built with Streamlit.

Workflow:
1. Resume Upload  →  auto-extraction of skills, experience & education
2. Lightweight NLP (regex + India-aware taxonomy)
3. Role Compatibility Scoring (Top 4 Roles)
4. Job Openings Recommendations
"""

import html
import os
import sys
from typing import Any, Dict

import streamlit as st

# ── Ensure package-relative imports work ────────────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from models.keyword_extractor import (
    parse_resume,
    TECH_SKILLS_TAXONOMY,
    CANONICAL_SKILL_MAP,
)
from utils.matcher import rank_top_roles
from utils.job_fetcher import fetch_live_jobs_for_role, SUPPORTED_COUNTRIES

def _get_config_secret(name: str) -> str:
    """Reads an optional API credential from environment, .env, or st.secrets."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_path = os.path.join(CURRENT_DIR, ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == name:
                        return v.strip().strip('"').strip("'")
        except OSError:
            pass
    try:
        secret_val = st.secrets.get(name, "")
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    return ""


# ── Shared UI vocabulary ─────────────────────────────────────────────────────
EDU_OPTIONS = [
    "Not Specified",
    "10th Pass",
    "12th Pass",
    "ITI Certificate",
    "Bootcamp / Professional Certification",
    "Diploma",
    "Associate's Degree",
    "Bachelor's (B.A.)", "Bachelor's (B.Com)", "Bachelor's (BCA)",
    "Bachelor's (B.Sc)", "Bachelor's (BBA)", "Bachelor's (B.E.)",
    "Bachelor's (B.Tech)", "Bachelor's Degree",
    "Master's (M.A.)", "Master's (M.Com)", "Master's (MCA)",
    "Master's (M.Sc)", "Master's (MBA)", "Master's (M.E.)",
    "Master's (M.Tech)", "Master's Degree",
    "Doctorate (Ph.D.)",
]

GENDER_OPTIONS = ["Prefer not to say", "Female", "Male", "Other"]

# Maps the UI label to the token the scoring engine understands.
GENDER_MAP = {
    "Prefer not to say": "neutral",
    "Female": "female",
    "Male": "male",
    "Other": "neutral",
}

SCOPE_DOMESTIC = "Domestic (India)"
SCOPE_INTERNATIONAL = "International"

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Skill-to-Job Matcher",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
_CSS = os.path.join(CURRENT_DIR, "assets", "style.css")
if os.path.exists(_CSS):
    with open(_CSS, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Sidebar (API settings only, collapsed by default) ─────────────────────────
with st.sidebar:
    st.markdown("#### Live Job API")
    st.caption("Optional Adzuna keys enable local city/on-site listings.")
    st.text_input(
        "Adzuna App ID",
        value=_get_config_secret("ADZUNA_APP_ID"),
        key="adzuna_app_id",
        placeholder="Optional",
    )
    st.text_input(
        "Adzuna App Key",
        value=_get_config_secret("ADZUNA_APP_KEY"),
        type="password",
        key="adzuna_app_key",
        placeholder="Optional",
    )

# ── Sticky Minimal Navbar & Page Intro ────────────────────────────────────────
st.markdown("""
<nav class="top-nav" aria-label="Primary">
    <a class="top-nav__brand" href="#profile">SkillMatch</a>
    <div class="top-nav__links">
        <a class="top-nav__link" href="#profile">Profile</a>
        <a class="top-nav__link" href="#matches">Role Matches</a>
        <a class="top-nav__link" href="#openings">Openings</a>
    </div>
    <details class="mobile-nav">
        <summary aria-label="Open menu">Menu</summary>
        <div class="mobile-nav__menu">
            <a class="mobile-nav__item" href="#profile">Profile</a>
            <a class="mobile-nav__item" href="#matches">Role Matches</a>
            <a class="mobile-nav__item" href="#openings">Openings</a>
        </div>
    </details>
</nav>
""", unsafe_allow_html=True)

st.markdown("""
<div id="profile" class="page-intro">
    <h1 class="page-intro__title">Skill-to-Job Matcher</h1>
    <p class="page-intro__sub">Upload a resume or select your skills to evaluate role compatibility and browse active openings.</p>
</div>
""", unsafe_allow_html=True)

# ── Initialise session defaults ───────────────────────────────────────────────
_DEFAULTS = {
    "extracted_skills": [],
    "user_experience": 0.0,
    "internship_months": 0,
    "user_education": "Not Specified",
    "degree_field": "",
    "user_age": 0.0,
    "user_gender": "Prefer not to say",
    "job_scope": SCOPE_DOMESTIC,
    "target_country": "India",
    "source_mode": "manual",
    "analyzed": False,
}
for k, v in _DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ── Input Tabs ────────────────────────────────────────────────────────────────
tab_upload, tab_manual = st.tabs([
    "Upload Resume / CV",
    "Manual Skill Entry",
])

def _stamp_demographics(prefix: str) -> None:
    """Marks a tab as the one whose demographics were edited most recently.

    Streamlit renders every tab on every rerun, so both tab blocks exist at
    once. Each keeps its own widget keys and the most recently edited one
    wins — that way a candidate can set age on the resume tab, then switch to
    the manual tab to change the target country, and both survive.
    """
    st.session_state["demo_source"] = prefix


def _render_demographics(prefix: str) -> None:
    """Renders target market selection and optional suitability filters."""
    current = _resolve_demographics()

    c_scope, c_country = st.columns([1, 1])
    with c_scope:
        scope = st.radio(
            "Target market",
            options=[SCOPE_DOMESTIC, SCOPE_INTERNATIONAL],
            index=(
                [SCOPE_DOMESTIC, SCOPE_INTERNATIONAL].index(current["scope"])
                if current["scope"] in [SCOPE_DOMESTIC, SCOPE_INTERNATIONAL]
                else 0
            ),
            horizontal=True,
            key=f"demo_{prefix}_scope",
            on_change=_stamp_demographics,
            args=(prefix,),
        )

    with c_country:
        if scope == SCOPE_INTERNATIONAL:
            intl_countries = [c for c in SUPPORTED_COUNTRIES if c != "India"]
            default_country = current["country"] if current["country"] in intl_countries else "United Arab Emirates"
            st.selectbox(
                "Target country",
                options=intl_countries,
                index=intl_countries.index(default_country) if default_country in intl_countries else 0,
                key=f"demo_{prefix}_country",
                on_change=_stamp_demographics,
                args=(prefix,),
                help="Search or pick from 42 supported international markets.",
            )

    with st.expander("Optional filters (Age & Gender)", expanded=False):
        c_age, c_gen = st.columns(2)
        with c_age:
            st.number_input(
                "Age (years)",
                min_value=0,
                max_value=70,
                value=int(current["age"]),
                step=1,
                key=f"demo_{prefix}_age",
                on_change=_stamp_demographics,
                args=(prefix,),
                help="Optional (0 = skip). Modulates suitability (4% weight) only for physically demanding roles.",
            )
        with c_gen:
            st.selectbox(
                "Gender",
                options=GENDER_OPTIONS,
                index=(
                    GENDER_OPTIONS.index(current["gender"])
                    if current["gender"] in GENDER_OPTIONS
                    else 0
                ),
                key=f"demo_{prefix}_gender",
                on_change=_stamp_demographics,
                args=(prefix,),
                help="Optional (3% weight). Used only for statutory role preferences; never excludes a role.",
            )


def _resolve_demographics() -> Dict[str, Any]:
    """Returns the demographics currently in force and syncs session state.

    The most recently edited tab wins; before any edit, the resume tab leads
    if a resume is loaded and the manual tab leads otherwise.
    """
    source = st.session_state.get("demo_source")
    if not source:
        source = "upload" if st.session_state.get("source_mode") == "resume" else "manual"

    def _from(prefix: str) -> Dict[str, Any]:
        return {
            "age": st.session_state.get(f"demo_{prefix}_age", 0),
            "gender": st.session_state.get(f"demo_{prefix}_gender", "Prefer not to say"),
            "scope": st.session_state.get(f"demo_{prefix}_scope", SCOPE_DOMESTIC),
            "country": st.session_state.get(f"demo_{prefix}_country", "United Arab Emirates"),
        }

    values = _from(source)

    st.session_state["user_age"] = float(values["age"] or 0)
    st.session_state["user_gender"] = values["gender"]
    st.session_state["job_scope"] = values["scope"]
    st.session_state["target_country"] = (
        "India" if values["scope"] == SCOPE_DOMESTIC else (values["country"] or "India")
    )
    return values


# ════════════════════════════════════════════════════════════════════════════
#  TAB 1 — Resume Upload  (primary, preferred)
# ════════════════════════════════════════════════════════════════════════════
with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload resume (PDF, DOCX, TXT, CSV)",
        type=["pdf", "docx", "txt", "csv"],
        help="Automatically extracts skills, work timestamps, internships, and degree.",
    )

    if uploaded_file is not None:
        # Only parse when the file itself changes.  Re-parsing on every rerun
        # would overwrite the values the candidate edited under
        # "Fine-tune extracted values" (the expander below).
        if st.session_state.get("parsed_file_name") != uploaded_file.name:
            with st.spinner("Parsing resume…"):
                parsed = parse_resume(uploaded_file, uploaded_file.name)

            # ── Store in session state (auto-fill everything) ─────────────────
            st.session_state["extracted_skills"] = parsed.get("skills", [])
            st.session_state["user_experience"]  = parsed.get("experience_years", 0.0)
            st.session_state["internship_months"] = parsed.get("internship_months", 0)
            st.session_state["user_education"]   = parsed.get("education", "Not Specified")
            st.session_state["degree_field"]     = parsed.get("degree_field", "")
            st.session_state["source_mode"]      = "resume"
            st.session_state["parsed_file_name"] = uploaded_file.name
            st.session_state["parsed_word_count"] = parsed.get("word_count", 0)
    else:
        # The upload was cleared — hand control back to the manual tab.
        st.session_state["parsed_file_name"] = None
        if st.session_state.get("source_mode") == "resume":
            st.session_state["source_mode"] = "manual"

    if uploaded_file is not None:
        exp_val     = st.session_state["user_experience"]
        intern_val  = st.session_state["internship_months"]
        edu_val     = st.session_state["user_education"]
        field_val   = st.session_state["degree_field"]
        skills_list = st.session_state["extracted_skills"]

        # ── Summary metrics ───────────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Skills", len(skills_list))
        with c2:
            st.metric("Experience", f"{exp_val} yrs")
        with c3:
            st.metric("Internship", f"{intern_val} mo")
        with c4:
            edu_display = edu_val if edu_val != "Not Specified" else "—"
            st.metric("Education", edu_display)

        if field_val:
            st.caption(f"Field: **{field_val}**")

        # ── Skill tags ────────────────────────────────────────────────────────
        if skills_list:
            tags_html = " ".join(
                f"<span class='skill-tag skill-tag-matched'>{html.escape(s)}</span>"
                for s in skills_list
            )
            st.markdown(f"<div class='tag-container'>{tags_html}</div>", unsafe_allow_html=True)
        else:
            st.warning("No matching skills detected. Try Manual Skill Entry.")

        # ── Inline adjustments (optional, not required) ───────────────────────
        with st.expander("Edit extracted values"):
            adj_exp    = st.slider(
                "Experience (years):",
                0.0, 30.0, float(exp_val), 0.5,
                key="adj_exp_input",
            )
            adj_intern = st.number_input(
                "Internship (months):",
                min_value=0,
                value=int(intern_val),
                step=1,
                key="adj_intern_input",
            )
            adj_edu = st.selectbox(
                "Highest education:",
                options=EDU_OPTIONS,
                index=EDU_OPTIONS.index(edu_val) if edu_val in EDU_OPTIONS else 0,
                key="adj_edu_input",
            )
            if st.button("Apply", key="apply_adjustments_btn"):
                st.session_state["user_experience"]  = adj_exp
                st.session_state["internship_months"] = int(adj_intern)
                st.session_state["user_education"]   = adj_edu
                st.success("Updated.")

    _render_demographics("upload")

# ════════════════════════════════════════════════════════════════════════════
#  TAB 2 — Manual Entry  (fallback)
# ════════════════════════════════════════════════════════════════════════════
with tab_manual:
    # Only accept manual input if no resume has been uploaded this session
    if st.session_state["source_mode"] == "resume":
        st.info("Resume active — clear the uploaded file to enter skills manually.")
    else:
        # Build canonical skill options
        skill_options = sorted({CANONICAL_SKILL_MAP.get(s, s.title()) for s in TECH_SKILLS_TAXONOMY})

        # Safe defaults that exist in the canonicalized set
        safe_defaults = [s for s in ["Python", "Sql", "Machine Learning", "Data Analysis", "Git"] if s in skill_options]

        manual_skills = st.multiselect(
            "Skills",
            options=skill_options,
            default=safe_defaults,
            key="manual_skills_input",
        )

        _EXP_TIERS = {"Fresher": 0.0, "Junior": 2.0, "Mid-Level": 4.0, "Senior": 7.0}

        def _tier_from_years(yrs: float) -> str:
            if yrs <= 0.0:
                return "Fresher"
            if yrs <= 2.5:
                return "Junior"
            if yrs <= 5.5:
                return "Mid-Level"
            return "Senior"

        def _on_tier_change() -> None:
            tier = st.session_state.get("manual_exp_tier")
            if tier in _EXP_TIERS:
                st.session_state["manual_exp_input"] = _EXP_TIERS[tier]

        def _on_slider_change() -> None:
            yrs = float(st.session_state.get("manual_exp_input", 0.0))
            st.session_state["manual_exp_tier"] = _tier_from_years(yrs)

        st.session_state.setdefault("manual_exp_input", 2.0)
        st.session_state.setdefault("manual_exp_tier", _tier_from_years(st.session_state["manual_exp_input"]))

        col_exp, col_edu = st.columns(2)
        with col_exp:
            st.segmented_control(
                "Experience level",
                options=list(_EXP_TIERS.keys()),
                key="manual_exp_tier",
                on_change=_on_tier_change,
            )
            manual_exp = st.slider(
                "Experience (years)",
                0.0, 20.0, step=0.5,
                key="manual_exp_input",
                on_change=_on_slider_change,
            )
            manual_intern = st.number_input(
                "Internship (months)",
                min_value=0,
                value=0,
                step=1,
                key="manual_intern_input",
            )
        with col_edu:
            manual_edu = st.selectbox(
                "Education",
                options=EDU_OPTIONS,
                index=EDU_OPTIONS.index("Bachelor's (B.Tech)"),
                key="manual_edu_input",
            )

        st.session_state["extracted_skills"] = manual_skills
        st.session_state["user_experience"]  = manual_exp
        st.session_state["internship_months"] = int(manual_intern)
        st.session_state["user_education"]   = manual_edu
        st.session_state["source_mode"]      = "manual"

    _render_demographics("manual")

# ════════════════════════════════════════════════════════════════════════════
#  ANALYSE BUTTON
# ════════════════════════════════════════════════════════════════════════════
if st.button("Find Matching Roles & Live Jobs", type="primary", use_container_width=True):
    st.session_state["analyzed"] = True

# ════════════════════════════════════════════════════════════════════════════
#  RESULTS
# ════════════════════════════════════════════════════════════════════════════
if st.session_state.get("analyzed"):
    active_skills  = st.session_state.get("extracted_skills", [])
    active_exp     = st.session_state.get("user_experience", 0.0)
    active_intern  = st.session_state.get("internship_months", 0)
    active_edu     = st.session_state.get("user_education", "Not Specified")
    active_age     = float(st.session_state.get("user_age", 0.0) or 0.0)
    active_gender  = GENDER_MAP.get(
        st.session_state.get("user_gender", "Prefer not to say"),
        "neutral",
    )
    active_scope   = st.session_state.get("job_scope", SCOPE_DOMESTIC)
    active_country = st.session_state.get("target_country", "India")

    if not active_skills:
        st.error("Add at least one skill to match roles.")
    else:
        market_label = active_country if active_scope == SCOPE_INTERNATIONAL else "India"
        exp_pill = f"{active_exp}y exp" + (f" + {active_intern}m intern" if active_intern > 0 else "")
        basis_pill = html.escape(f"{exp_pill} • {active_edu} • {market_label}")
        st.markdown(
            f"<div id='matches' class='section-head'>"
            f"<span class='section-head-title'>Top Role Matches</span>"
            f"<span class='section-head-pill'>{basis_pill}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        ranked_roles = rank_top_roles(
            user_skills=active_skills,
            user_experience=active_exp,
            user_education=active_edu,
            internship_months=active_intern,
            user_age=active_age,
            user_gender=active_gender,
            top_n=4,
        )

        for idx, role in enumerate(ranked_roles):
            score = role["compatibility_score"]
            badge_cls = "score-high" if score >= 75 else ("score-mid" if score >= 50 else "score-low")
            cat_esc = html.escape(str(role["category"]).upper())
            title_esc = html.escape(str(role["title"]))
            desc_esc = html.escape(str(role["description"]))
            sal_esc = html.escape(str(role.get("typical_salary_lpa", "—")))

            st.markdown(f"""
            <div class="match-card" style="animation-delay:{idx * 75}ms">
                <div class="match-card-header">
                    <div>
                        <span class="match-rank">#{idx+1} • {cat_esc}</span>
                        <div class="match-role-title">{title_esc}</div>
                    </div>
                    <span class="score-badge {badge_cls}">{score}% Match</span>
                </div>
                <div class="match-desc">{desc_esc}</div>
                <div class="match-meta">
                    <span>Salary: <strong>₹{sal_esc} LPA</strong></span>
                    <span>Min exp: <strong>{role['min_experience']} yr(s)</strong></span>
                    <span>Core skills: <strong>{role['matched_required_count']}/{role['required_skills_count']}</strong></span>
                </div>
                <div class="neo-progress-track">
                    <div class="neo-progress-fill" style="width:{score}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.caption("Matched")
                if role["matched_skills"]:
                    tags = " ".join(
                        f"<span class='skill-tag skill-tag-matched'>{html.escape(s)}</span>"
                        for s in role["matched_skills"]
                    )
                else:
                    tags = "<span style='font-size:0.8rem;color:#64748b;'>None</span>"
                st.markdown(f"<div class='tag-container'>{tags}</div>", unsafe_allow_html=True)
            with col_m2:
                st.caption("To learn")
                if role["missing_skills"]:
                    tags = " ".join(
                        f"<span class='skill-tag skill-tag-missing'>{html.escape(s)}</span>"
                        for s in role["missing_skills"]
                    )
                else:
                    tags = "<span style='font-size:0.8rem;color:#34d399;'>Core covered</span>"
                st.markdown(f"<div class='tag-container'>{tags}</div>", unsafe_allow_html=True)

            st.markdown("<div style='margin-bottom:1.1rem;'></div>", unsafe_allow_html=True)

        # ── Job Openings ─────────────────────────────────────────────────────
        st.markdown("<div id='openings' style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)

        c_filter1, c_filter2, c_filter3 = st.columns([2, 1, 1])
        with c_filter1:
            selected_role = st.selectbox(
                "Role",
                options=[r["title"] for r in ranked_roles],
                index=0,
            )
        with c_filter2:
            work_type = st.selectbox("Work mode", ["All", "Remote", "Hybrid", "On-site"])
        with c_filter3:
            market_options = ["All"] + [c for c in SUPPORTED_COUNTRIES]
            default_market = "India" if active_scope == SCOPE_DOMESTIC else active_country
            if default_market not in market_options:
                default_market = "All"
            listing_market = st.selectbox(
                "Market",
                options=market_options,
                index=market_options.index(default_market),
            )

        with st.spinner(f"Fetching openings for {selected_role}…"):
            jobs, job_stats = fetch_live_jobs_for_role(
                selected_role,
                work_type_filter=work_type,
                limit=5,
                country_filter=None if listing_market == "All" else listing_market,
                country=active_country,
                adzuna_app_id=st.session_state.get("adzuna_app_id", ""),
                adzuna_app_key=st.session_state.get("adzuna_app_key", ""),
            )

        if jobs:
            status_parts = []
            if job_stats["live_count"]:
                status_parts.append(f"{job_stats['live_count']} Live")
            if job_stats["sample_count"]:
                status_parts.append(f"{job_stats['sample_count']} Curated")
            status_pill = " • ".join(status_parts)
            st.markdown(
                f"<div class='section-head'>"
                f"<span class='section-head-title'>Openings</span>"
                f"<span class='section-head-pill'>{status_pill}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            for idx, job in enumerate(jobs):
                is_live = bool(job.get("is_live"))
                src_label = html.escape(str(job.get("source") or ("Live" if is_live else "Sample")))
                badge_html = (
                    f"<span class='source-badge source-badge-live'>LIVE • {src_label}</span>"
                    if is_live
                    else f"<span class='source-badge source-badge-sample'>SAMPLE • {src_label}</span>"
                )
                posted = html.escape(str(job.get("posted_date") or ""))
                posted_span = f"<span>{posted}</span>" if posted else ""
                title_esc = html.escape(str(job.get("job_title") or ""))
                company_esc = html.escape(str(job.get("company") or ""))
                loc_esc = html.escape(str(job.get("location") or ""))
                wt_esc = html.escape(str(job.get("work_type") or ""))
                sal_esc = html.escape(str(job.get("salary_range") or ""))
                country_esc = html.escape(str(job.get("country") or "India"))
                skills_esc = html.escape(str(job.get("skills_required") or ""))
                apply_url = str(job.get("apply_url") or "#")
                if not (apply_url.startswith("https://") or apply_url.startswith("http://")):
                    apply_url = "#"
                apply_esc = html.escape(apply_url, quote=True)
                li_esc = html.escape(str(job.get("live_search_linkedin") or "#"), quote=True)
                in_esc = html.escape(str(job.get("live_search_indeed") or "#"), quote=True)

                st.markdown(f"""
                <div class="job-listing-card" style="animation-delay:{idx * 65}ms">
                    <div class="job-info-col">
                        <div class="job-card-title">
                            {title_esc}{badge_html}
                        </div>
                        <div class="job-meta-row">
                            <span>{company_esc}</span>
                            <span>{loc_esc}</span>
                            <span>{wt_esc}</span>
                            <span>{sal_esc}</span>
                            <span>{country_esc}</span>
                            {posted_span}
                        </div>
                        <div class="job-skills-line">
                            <strong>Skills:</strong> {skills_esc}
                        </div>
                    </div>
                    <div class="job-actions-col">
                        <a href="{apply_esc}" target="_blank" rel="noopener" class="apply-button-link">Apply Now</a>
                        <a href="{li_esc}" target="_blank" rel="noopener" class="apply-button-link apply-button-alt">Search LinkedIn</a>
                        <a href="{in_esc}" target="_blank" rel="noopener" class="apply-button-link apply-button-alt">Search Indeed</a>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info(
                f"No openings found for '{selected_role}'"
                f"{f' in {listing_market}' if listing_market != 'All' else ''}"
                f" ({work_type})."
            )
