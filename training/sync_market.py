import argparse, asyncio, json, sqlite3
from datetime import datetime, timezone
from app.clients.adzuna import adzuna
from app.nlp.parser import extract_skills
from app.config import settings
from app.core import init_db

async def main(roles):
    init_db()
    con=sqlite3.connect(settings.database_path)
    for role in roles:
        data=await adzuna.search_jobs(role, limit=50)
        jobs=data.get("results",[])
        salaries=[j.get("salary_min") for j in jobs if j.get("salary_min")]
        skills={}
        for j in jobs:
            for s in extract_skills(j.get("title","")+" "+j.get("description","")):
                skills[s]=skills.get(s,0)+1
        con.execute(
            "INSERT INTO market_snapshots(captured_at,role,location,job_count,avg_salary,skills_json) VALUES(?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(),role,settings.adzuna_country,len(jobs),
             sum(salaries)/len(salaries) if salaries else None,
             json.dumps(skills))
        )
        print(role, len(jobs))
    con.commit(); con.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--roles",default="Data Scientist,Machine Learning Engineer,Data Analyst")
    args=ap.parse_args()
    asyncio.run(main([x.strip() for x in args.roles.split(",") if x.strip()]))
