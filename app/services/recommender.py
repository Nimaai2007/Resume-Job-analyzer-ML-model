import math, re, statistics, sqlite3
from datetime import datetime, timezone
from app.clients.adzuna import adzuna
from app.clients.onet import onet
from app.ml.model import model
from app.nlp.parser import extract_skills, normalize_skill, TITLE_ALIASES
from app.config import settings

COMMON_ROLES = [
    "Data Scientist","Machine Learning Engineer","Data Analyst","Software Engineer",
    "Backend Engineer","Frontend Engineer","DevOps Engineer","Cloud Engineer",
    "AI Engineer","Business Analyst","Cybersecurity Analyst"
]

def market_stats(role, jobs):
    if not jobs:
        return {"demand": 0.0, "momentum": 0.0, "salary_min": None, "salary_max": None}
    salaries = []
    skill_counts = {}
    for j in jobs:
        if j.get("salary_min"): salaries.append(j["salary_min"])
        if j.get("salary_max"): salaries.append(j["salary_max"])
        for s in extract_skills(j.get("description","") + " " + j.get("title","")):
            skill_counts[s] = skill_counts.get(s,0)+1
    demand = min(1.0, len(jobs)/100.0)
    # Momentum is based on the current snapshot unless a prior snapshot exists.
    con = sqlite3.connect(settings.database_path)
    row = con.execute(
        "SELECT job_count FROM market_snapshots WHERE role=? ORDER BY id DESC LIMIT 1 OFFSET 1", (role,)
    ).fetchone()
    con.close()
    previous = row[0] if row else len(jobs)
    momentum = (len(jobs)-previous)/max(1,previous)
    momentum = max(-1.0, min(1.0, momentum))
    return {
        "demand": demand,
        "momentum": momentum,
        "salary_min": min(salaries) if salaries else None,
        "salary_max": max(salaries) if salaries else None,
        "top_skills": sorted(skill_counts, key=skill_counts.get, reverse=True)[:12]
    }

async def onet_context(role):
    if not onet.enabled():
        return {"code": None, "skills": [], "technologies": []}
    search = await onet.search(role)
    occs = search.get("occupation", [])
    if not occs:
        return {"code": None, "skills": [], "technologies": []}
    code = occs[0]["code"]
    skills = [x["name"] for x in (await onet.skills(code)).get("element", [])]
    tech = [x["title"] for x in (await onet.technologies(code)).get("category", [])]
    return {"code": code, "skills": skills, "technologies": tech}

def role_score(resume, role, market, onet_data, job_description):
    job = {
        "title": role,
        "description": job_description,
        "skills": [normalize_skill(x) for x in (market.get("top_skills",[]) + extract_skills(" ".join(onet_data.get("technologies",[]))))],
        "experience_required": 0
    }
    row = {"resume": resume, "job": job, "market": market}
    if model and model.trained:
        prob = float(model.predict_proba([row])[0])
    else:
        overlap = len(set(resume["skills"]) & set(job["skills"])) / max(1, len(job["skills"]))
        prob = 0.25 + 0.6 * overlap + 0.15 * max(0, market.get("momentum",0))
    return max(0.0, min(1.0, prob)), job

async def recommend(resume):
    candidates = []
    for role in COMMON_ROLES:
        try:
            data = await adzuna.search_jobs(role, limit=20)
            jobs = data.get("results", [])
        except Exception:
            jobs = []
        stats = market_stats(role, jobs)
        onet_data = await onet_context(role)
        description = " ".join(j.get("description","") for j in jobs[:5])
        score, job = role_score(resume, role, stats, onet_data, description)
        required = set(job["skills"])
        gaps = sorted(required - set(resume["skills"]))[:8]
        if stats["momentum"] > 0.10:
            trend = "rising"
        elif stats["momentum"] < -0.10:
            trend = "declining"
        else:
            trend = "stable"
        candidates.append({
            "role": role,
            "compatibility": round(score*100,1),
            "trend": trend,
            "trend_momentum": round(stats["momentum"],3),
            "salary_min": stats["salary_min"],
            "salary_max": stats["salary_max"],
            "required_skill_upgrades": gaps,
            "market_demand": round(stats["demand"],3),
            "onet_code": onet_data.get("code"),
            "onet_skills": onet_data.get("skills",[])[:10],
            "onet_technologies": onet_data.get("technologies",[])[:10]
        })
    candidates.sort(key=lambda x: (x["compatibility"], x["trend_momentum"]), reverse=True)
    return candidates[:10]

def resume_strength(resume):
    score = 0
    score += min(25, len(resume.get("skills",[]))*2)
    score += min(25, resume.get("experience_years",0)*4)
    score += min(15, len(resume.get("education",[]))*10)
    score += min(10, len(resume.get("certifications",[]))*3)
    score += 10 if resume.get("projects") else 0
    score += 10 if resume.get("achievements") else 0
    score += 5 if resume.get("contact",{}).get("email") else 0
    return round(min(100, score),1)
