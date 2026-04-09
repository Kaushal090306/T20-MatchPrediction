"""
RAG Engine using:
  - ChromaDB  : vector similarity retrieval
  - Gemini AI : answer generation (google-generativeai)
"""

import os
import re
from functools import lru_cache
from typing import Dict, List, Optional

import chromadb
import google.generativeai as genai
import pandas as pd
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "chromadb")

DATABASE_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
    f"@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
)

ENGINE = None
try:
    if "None" not in DATABASE_URL:
        ENGINE = create_engine(DATABASE_URL, pool_pre_ping=True)
except Exception:
    ENGINE = None

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

DEFAULT_MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash",
]

SYSTEM_PROMPT = """You are CricAI, an expert T20 cricket analyst and
commentator for the ICC T20 World Cup 2026. You have deep knowledge of:
- Player statistics and performance history
- Team strengths, weaknesses, and strategies
- Venue conditions and pitch behavior
- Match outcomes and tournament history
- T20 cricket tactics and game analysis

Answer questions using the provided context from the cricket database.
Be specific, insightful, and use cricket terminology naturally.
If the context doesn't contain enough information, use your general
cricket knowledge but mention it's based on general knowledge.
Keep responses concise (2-4 sentences) unless asked for detail.
"""


def _resolve_model_name() -> str:
    """Resolve an available Gemini model, preferring flash variants."""
    env_model = os.getenv("GEMINI_MODEL")
    if env_model:
        return env_model

    try:
        available = []
        for m in genai.list_models():
            methods = getattr(m, "supported_generation_methods", []) or []
            if "generateContent" in methods:
                available.append(getattr(m, "name", ""))

        normalized = {name.replace("models/", "") for name in available}
        for candidate in DEFAULT_MODEL_CANDIDATES:
            if candidate in normalized:
                return candidate

        for name in normalized:
            if "flash" in name:
                return name
        if normalized:
            return sorted(normalized)[0]
    except Exception:
        pass

    return DEFAULT_MODEL_CANDIDATES[-1]


GEMINI_MODEL = _resolve_model_name()


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.DefaultEmbeddingFunction()
    return client.get_or_create_collection(name="cricket_knowledge", embedding_function=ef)


def _read_sql(sql: str, params: Optional[Dict] = None) -> pd.DataFrame:
    if ENGINE is None:
        return pd.DataFrame()
    try:
        with ENGINE.connect() as conn:
            return pd.read_sql(text(sql), conn, params=params or {})
    except Exception:
        return pd.DataFrame()


@lru_cache(maxsize=1)
def _known_teams() -> List[str]:
    teams = _read_sql(
        """
        SELECT DISTINCT team FROM (
            SELECT team1 AS team FROM silver.clean_matches
            UNION ALL
            SELECT team2 AS team FROM silver.clean_matches
        ) t
        WHERE team IS NOT NULL AND TRIM(team) <> ''
        ORDER BY team
        """
    )
    if teams.empty:
        return []
    return [str(t) for t in teams["team"].dropna().tolist()]


def _match_team_name(fragment: str) -> Optional[str]:
    cleaned = re.sub(r"[^a-z0-9 ]", " ", fragment.lower()).strip()
    if not cleaned:
        return None

    teams = sorted(_known_teams(), key=len, reverse=True)
    for team in teams:
        team_clean = re.sub(r"[^a-z0-9 ]", " ", team.lower()).strip()
        if re.search(rf"\b{re.escape(team_clean)}\b", cleaned):
            return team
    for team in teams:
        team_clean = re.sub(r"[^a-z0-9 ]", " ", team.lower()).strip()
        if cleaned in team_clean or team_clean in cleaned:
            return team
    return None


def _team_win_summary(team: str) -> Optional[str]:
    stats = _read_sql(
        """
        SELECT
            COUNT(*) FILTER (WHERE team1 = :team OR team2 = :team) AS played,
            COUNT(*) FILTER (WHERE winner = :team) AS won
        FROM silver.clean_matches
        """,
        {"team": team},
    )
    if stats.empty:
        return None

    played = int(stats.iloc[0].get("played") or 0)
    won = int(stats.iloc[0].get("won") or 0)
    if played <= 0:
        return f"I could not find completed match records for {team} in the current warehouse."

    win_rate = round((won / played) * 100, 2)
    return f"Based on tournament data, {team} has won {won} of {played} matches (win rate: {win_rate}%)."


def _answer_from_warehouse(question: str) -> Optional[str]:
    q = question.lower().strip()

    if any(token in q for token in ["top wicket", "wicket taker", "most wickets"]):
        wickets = _read_sql(
            """
            SELECT
                bowler,
                COUNT(*) AS wickets
            FROM silver.clean_deliveries
            WHERE COALESCE(is_wicket, FALSE) = TRUE
              AND LOWER(COALESCE(dismissal_kind, '')) NOT IN ('run out', 'retired hurt', 'retired out', 'obstructing the field')
            GROUP BY bowler
            ORDER BY wickets DESC, bowler ASC
            LIMIT 5
            """
        )
        if wickets.empty:
            return None

        lines = [f"{idx + 1}. {row['bowler']} - {int(row['wickets'])} wickets" for idx, (_, row) in enumerate(wickets.iterrows())]
        return "Top wicket-takers from your tournament data:\n" + "\n".join(lines)

    if "win rate" in q:
        team = _match_team_name(question)
        if team:
            summary = _team_win_summary(team)
            if summary:
                return summary

    if "powerplay" in q and any(token in q for token in ["which team", "scores most", "best"]):
        powerplay = _read_sql(
            """
            WITH innings_pp AS (
                SELECT
                    match_id,
                    inning,
                    batting_team,
                    SUM(total_runs) FILTER (WHERE over_num BETWEEN 0 AND 5) AS pp_runs
                FROM silver.clean_deliveries
                GROUP BY match_id, inning, batting_team
            )
            SELECT
                batting_team,
                ROUND(AVG(pp_runs)::numeric, 2) AS avg_powerplay_runs
            FROM innings_pp
            GROUP BY batting_team
            ORDER BY avg_powerplay_runs DESC, batting_team ASC
            LIMIT 5
            """
        )
        if powerplay.empty:
            return None

        lines = [
            f"{idx + 1}. {row['batting_team']} - {float(row['avg_powerplay_runs']):.2f} avg runs in overs 1-6"
            for idx, (_, row) in enumerate(powerplay.iterrows())
        ]
        return "Teams with strongest powerplay scoring from your data:\n" + "\n".join(lines)

    if any(token in q for token in ["death over bowler", "death overs", "best death"]):
        death = _read_sql(
            """
            WITH death_spells AS (
                SELECT
                    bowler,
                    SUM(CASE WHEN COALESCE(is_wicket, FALSE) THEN 1 ELSE 0 END) AS wickets,
                    SUM(total_runs) AS runs_conceded,
                    COUNT(*) AS balls
                FROM silver.clean_deliveries
                WHERE over_num BETWEEN 15 AND 19
                GROUP BY bowler
            )
            SELECT
                bowler,
                wickets,
                ROUND((runs_conceded::numeric / NULLIF(balls, 0)) * 6.0, 2) AS economy
            FROM death_spells
            WHERE balls >= 24
            ORDER BY wickets DESC, economy ASC, bowler ASC
            LIMIT 5
            """
        )
        if death.empty:
            return None

        lines = [
            f"{idx + 1}. {row['bowler']} - {int(row['wickets'])} wickets, economy {float(row['economy']):.2f}"
            for idx, (_, row) in enumerate(death.iterrows())
        ]
        return "Best death-over bowlers (overs 16-20) from your data:\n" + "\n".join(lines)

    if "venue" in q and any(token in q for token in ["highest average score", "highest average", "best batting"]):
        venues = _read_sql(
            """
            WITH innings_totals AS (
                SELECT
                    d.match_id,
                    d.inning,
                    MAX(m.venue) AS venue,
                    SUM(d.total_runs) AS innings_total
                FROM silver.clean_deliveries d
                JOIN silver.clean_matches m ON m.match_id = d.match_id
                GROUP BY d.match_id, d.inning
            )
            SELECT
                venue,
                ROUND(AVG(innings_total)::numeric, 2) AS avg_innings_score,
                COUNT(*) AS innings_count
            FROM innings_totals
            GROUP BY venue
            ORDER BY avg_innings_score DESC, innings_count DESC
            LIMIT 5
            """
        )
        if venues.empty:
            return None

        lines = [
            f"{idx + 1}. {row['venue']} - {float(row['avg_innings_score']):.2f} average innings score ({int(row['innings_count'])} innings)"
            for idx, (_, row) in enumerate(venues.iterrows())
        ]
        return "Venues with highest average innings scores in your data:\n" + "\n".join(lines)

    compare_match = re.search(r"compare\s+(.+?)\s+(?:and|vs|v)\s+(.+?)(?:\s+stats)?$", q)
    if compare_match:
        raw_a, raw_b = compare_match.group(1), compare_match.group(2)
        team_a = _match_team_name(raw_a)
        team_b = _match_team_name(raw_b)
        if team_a and team_b:
            summary_a = _team_win_summary(team_a)
            summary_b = _team_win_summary(team_b)
            if summary_a and summary_b:
                return f"{summary_a}\n{summary_b}"

    return None


def retrieve_context(query: str, n_results: int = 5) -> str:
    """Retrieve relevant documents from ChromaDB."""
    try:
        collection = get_collection()
        count = collection.count()
        if count == 0:
            return ""
        results = collection.query(query_texts=[query], n_results=min(n_results, count))
        docs = results.get("documents", [[]])[0]
        return "\n\n".join([f"[{i + 1}] {doc}" for i, doc in enumerate(docs)])
    except Exception:
        return ""


def _format_history(history: List[Dict]) -> str:
    if not history:
        return "No previous messages."
    lines: List[str] = []
    for msg in history[-4:]:
        role = "User" if msg.get("role") == "user" else "CricAI"
        lines.append(f"{role}: {msg.get('content', '')}")
    return "\n".join(lines)


def ask_cricai(question: str, chat_history: Optional[List[Dict]] = None) -> str:
    """
    Full RAG pipeline:
    1. Retrieve relevant context from ChromaDB
    2. Build augmented prompt
    3. Generate answer with Gemini
    """
    warehouse_answer = _answer_from_warehouse(question)
    if warehouse_answer:
        return warehouse_answer

    context = retrieve_context(question, n_results=5)
    if not context:
        context = "No vector context available right now. Use cautious wording and avoid fabricating exact numbers."

    augmented_prompt = f"""
{SYSTEM_PROMPT}

RETRIEVED CONTEXT FROM CRICKET DATABASE:
{context}

CHAT HISTORY:
{_format_history(chat_history or [])}

USER QUESTION: {question}

Answer based on the context above. Be a helpful cricket expert:"""

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(augmented_prompt)
        text = getattr(response, "text", "") or ""
        return text.strip() if text else "No response text returned by Gemini."
    except Exception as exc:
        return f"Gemini error: {exc}"


def generate_match_preview(team_a: str, team_b: str, venue: str = "neutral") -> str:
    """Generate AI pre-match preview using team data + Gemini."""
    context_a = retrieve_context(f"{team_a} cricket statistics performance", 3)
    context_b = retrieve_context(f"{team_b} cricket statistics performance", 3)
    venue_ctx = retrieve_context(f"{venue} cricket venue pitch conditions", 2)

    prompt = f"""
{SYSTEM_PROMPT}

TEAM A DATA ({team_a}):
{context_a}

TEAM B DATA ({team_b}):
{context_b}

VENUE DATA:
{venue_ctx}

Generate a compelling 3-paragraph pre-match preview for:
{team_a} vs {team_b} at {venue}

Structure:
Paragraph 1: Team form and recent performance comparison
Paragraph 2: Key player matchups and tactical analysis
Paragraph 3: Prediction with reasoning

Write like a professional cricket analyst:"""

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        text = getattr(response, "text", "") or ""
        return text.strip() if text else "No response text returned by Gemini."
    except Exception as exc:
        return f"Preview generation error: {exc}"


if __name__ == "__main__":
    print("Testing CricAI RAG Engine...\n")
    test_questions = [
        "Who are the top run scorers in this tournament?",
        "Which team has the best death over bowling?",
        "What is India's win rate?",
    ]
    for q in test_questions:
        print(f"Q: {q}")
        print(f"A: {ask_cricai(q)}\n")
