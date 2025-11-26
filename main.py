import random
import os
import time
from typing import List, Dict, Any
from fastapi import FastAPI
from fastapi.responses import HTMLResponse  # <--- Добавить эту строку
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import google.generativeai as genai

app = FastAPI()

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# --- НАСТРОЙКИ ---
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
genai.configure(api_key=GOOGLE_API_KEY)

# --- МОДЕЛИ ---
class GroupItem(BaseModel):
    name: str
    size: int = 0

class RoomItem(BaseModel):
    name: str
    capacity: int = 9999

class Assignment(BaseModel):
    teacher: str
    groups: List[str]
    subject: str
    count: int
    type: str 

class SessionData(BaseModel):
    teachers: List[str]
    subjects: List[str] = []
    groups: List[GroupItem]
    rooms: List[RoomItem]
    assignments: List[Assignment]
    teacher_prefs: Dict[str, str] = {}
    teacher_busy: Dict[str, List[str]] = {}
    days: List[str]
    times: List[str]

class ChatRequest(BaseModel):
    question: str
    schedule_context: str
    lang: str

# --- АЛГОРИТМ ---
@app.post("/generate")
def generate_schedule(data: SessionData):
    slots = []
    slot_map = {}
    for d in data.days:
        for t_idx, t in enumerate(data.times):
            s_name = f"{d} {t}"
            slots.append(s_name)
            slot_map[s_name] = {"day": d, "time_idx": t_idx}

    if not slots: return {"status": "error", "message": "Время не задано", "schedule": [], "errors": []}

    group_sizes = {g.name: g.size for g in data.groups}
    room_caps = {r.name: r.capacity for r in data.rooms}
    room_names = [r.name for r in data.rooms]
    max_cap = 0
    if data.rooms:
        max_cap = max(r.capacity for r in data.rooms)
        if max_cap == 0: max_cap = 9999

    tasks = []
    for assign in data.assignments:
        count = assign.count
        if assign.type == 'seminar':
            for group_name in assign.groups:
                for _ in range(count):
                    tasks.append({"teacher": assign.teacher, "groups": [group_name], "subject": assign.subject, "type": "seminar"})
        else:
            sorted_groups = sorted(assign.groups, key=lambda g: group_sizes.get(g, 0), reverse=True)
            current_stream = []
            current_size = 0
            streams = []
            for g in sorted_groups:
                sz = group_sizes.get(g, 0)
                if sz > max_cap:
                    streams.append([g]); continue
                if current_size + sz <= max_cap:
                    current_stream.append(g); current_size += sz
                else:
                    if current_stream: streams.append(current_stream)
                    current_stream = [g]; current_size = sz
            if current_stream: streams.append(current_stream)
            for s in streams:
                for _ in range(count):
                    tasks.append({"teacher": assign.teacher, "groups": s, "subject": assign.subject, "type": "lecture"})

    tasks.sort(key=lambda x: (x['type'] == 'lecture', len(x['groups']), sum(group_sizes.get(g,0) for g in x['groups'])), reverse=True)

    schedule = []
    errors = []
    occ_teachers = {s: set() for s in slots}
    occ_groups = {s: set() for s in slots}
    occ_rooms = {s: set() for s in slots}
    teacher_daily = {t: {d: set() for d in data.days} for t in data.teachers}

    for task in tasks:
        t_name = task["teacher"]
        t_groups = task["groups"]
        stud_count = sum(group_sizes.get(g, 0) for g in t_groups)
        
        def score(slot):
            info = slot_map[slot]
            exist = teacher_daily[t_name][info["day"]]
            if not exist: return 10
            dist = min(abs(info["time_idx"] - e) for e in exist)
            if dist == 1: return 100
            if dist == 2: return -50
            return 0
            
        avail = []
        for slot in slots:
            if t_name in occ_teachers[slot]: continue
            if any(g in occ_groups[slot] for g in t_groups): continue
            if t_name in data.teacher_busy and slot in data.teacher_busy[t_name]: continue
            avail.append(slot)
        avail.sort(key=score, reverse=True)

        placed = False
        reason = "Нет времени"
        for slot in avail:
            target = None
            def fits(r): return (room_caps.get(r, 9999) or 9999) >= stud_count
            
            if task['type'] != 'lecture' and t_name in data.teacher_prefs:
                pref = data.teacher_prefs[t_name]
                if pref not in occ_rooms[slot] and fits(pref): target = pref
            
            if not target:
                free = [r for r in room_names if r not in occ_rooms[slot]]
                free.sort(key=lambda r: room_caps.get(r, 9999))
                for r in free:
                    if fits(r): target = r; break
            
            if target:
                info = slot_map[slot]
                time_part = slot.replace(info["day"], "").strip()
                schedule.append({
                    "slot": slot, "day": info["day"], "time": time_part,
                    "teacher": t_name, "group": ", ".join(t_groups),
                    "subject": task["subject"], "room": target, "type": task["type"]
                })
                occ_teachers[slot].add(t_name)
                occ_rooms[slot].add(target)
                for g in t_groups: occ_groups[slot].add(g)
                teacher_daily[t_name][info["day"]].add(info["time_idx"])
                placed = True
                break
            else:
                reason = "Нет кабинетов"
        if not placed:
            errors.append(f"{task['subject']} ({t_name}): {reason}")

    schedule.sort(key=lambda x: slots.index(x["slot"]))
    return {"status": "success", "schedule": schedule, "errors": errors}

# --- УМНЫЙ ИИ (СТРОГИЙ РЕЖИМ) ---
@app.post("/ask_ai")
def ask_ai(payload: ChatRequest):
    
    prompt = f"""
    Ты — строгий аналитик данных (Data Analyst). Твоя задача — обработка JSON расписания.
    Данные: {payload.schedule_context}
    Вопрос: "{payload.question}"
    
    ПРАВИЛА ОТВЕТА:
    1. Определи язык вопроса (KZ или RU). Отвечай ТОЛЬКО на нем.
    
    2. ЗАПРЕТ НА БОЛТОВНЮ: 
       - Не пиши "Конечно", "Вот расписание", "Анализ данных". 
       - Сразу выдавай результат.
    
    3. ЕСЛИ ПРОСЯТ ТАБЛИЦУ (или изменить вид):
       - Выводи ТОЛЬКО Markdown таблицу.
       - Если просят поменять столбцы и строки местами — делай это точно.
       - Не добавляй выдуманные уроки. Используй только данные из JSON.
    
    4. ЕСЛИ ПРОСЯТ ФАЙЛ (Excel, CSV, файл):
       - Выдай ТОЛЬКО блок CSV.
       - Формат:
       :::csv_start:::
       Заголовок1,Заголовок2...
       Данные...
       :::csv_end:::
    """
    
    try:
        model = genai.GenerativeModel('gemini-2.0-flash') 
        response = model.generate_content(prompt)
        return {"answer": response.text}
    except Exception as e:
        return {"answer": f"Error: {str(e)}"}
# --- ОТДАЕМ HTML СТРАНИЦУ ---
@app.get("/", response_class=HTMLResponse)
def read_root():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

#if __name__ == "__main__":
#    port = int(os.environ.get("PORT", 8000))
#    uvicorn.run(app, host="0.0.0.0", port=port)
