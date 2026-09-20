import os
import json
import gspread
import pytz

from datetime import datetime
from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build

from ..chatbot import memory, gemini
from utils import config

trigger_words = ["catatan utang", "catat utang", "catatan hutang", "catat hutang", "catatkan utang", "catatkan hutang"]

BILL_PROMPT = """Selidikilah riwayat chat berikut, lalu buat pencatatan utang dari permintaan terakhir.
Balas HANYA dengan JSON (tanpa teks lain) dalam format:
{"nama_pembayar": "nama", "entry": [{"nama_pengutang": "nama", "barang": "nama barang", "harga": 10000}]}
harga harus berupa angka (integer) tanpa titik atau simbol mata uang.

Percakapan:
"""


def _parse_json(text):
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def parse_response(data):
    now = datetime.now(pytz.timezone('Asia/Jakarta'))
    formatted_date = now.strftime("%d-%m-%Y")
    merged = {}
    for item in data["entry"]:
        item_id = str(item["nama_pengutang"]).title()
        if item_id in merged:
            merged[item_id]["barang"] += " + " + item["barang"]
            merged[item_id]["harga"] += int(item["harga"])
        else:
            merged[item_id] = {"nama_pengutang": item_id, "harga": int(item["harga"]), "barang": item["barang"]}
    corrected_list = list(merged.values())
    payer = str(data["nama_pembayar"]).title()
    rows = []
    for entry in corrected_list:
        rows.append([
            formatted_date,
            entry["barang"],
            str(entry["harga"]),
            "",
            payer,
            entry["nama_pengutang"],
            "Belum diterima",
            "Belum dibayar"
        ])
    return rows

DB_FILE = "database.json"

def read_db():
    try:
        with open(DB_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"rooms": []}

def write_db(data):
    with open(DB_FILE, "w") as f:
        json.dump(data, f, indent=4)

def add_room(room_id, sheet_id):
    db = read_db()
    db["rooms"].append({"room_id": room_id, "sheet_id": sheet_id})
    write_db(db)

def get_room_id(room_id):
    db = read_db()
    room = next((room for room in db["rooms"] if room["room_id"] == room_id), None)
    return room["sheet_id"]

async def create_new_sheet(update, credentials):
    NOTE_TEMPLATE_SHEET_ID = os.environ.get("NOTE_TEMPLATE_SHEET_ID")
    drive_service = build('drive', 'v3', credentials=credentials)
    room_name = str(update.message.chat.title)
    if room_name == "None":
        room_name = str(update.message.chat.first_name)
    file_metadata = {
        'name': f'Catatan Utang {room_name}',
        'parents': ['root']
    }
    response = drive_service.files().copy(
        fileId=NOTE_TEMPLATE_SHEET_ID,
        body=file_metadata
    ).execute()
    new_sheet_id = response.get('id')
    permission = {
        'type': 'anyone',
        'role': 'writer'
    }
    drive_service.permissions().create(
        fileId=new_sheet_id,
        body=permission
    ).execute()
    add_room(str(update.message.chat.id), new_sheet_id)
    return new_sheet_id


async def main(update, context):
    load_dotenv()
    SERVICE_ACCOUNT_FILE = 'gapi-credentials.json'
    SCOPES = [
        'https://spreadsheets.google.com/feeds',
        'https://www.googleapis.com/auth/spreadsheets',
        'https://www.googleapis.com/auth/drive.file',
        'https://www.googleapis.com/auth/drive'
    ]
    credentials = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE, scopes=SCOPES
    )
    try:
        sheet_id = get_room_id(str(update.message.chat.id))
    except Exception:
        sheet_id = await create_new_sheet(update, credentials)
    client = gspread.authorize(credentials)
    spreadsheet = client.open_by_key(sheet_id)
    worksheet = spreadsheet.sheet1
    first_empty_row = len(list(filter(None, worksheet.col_values(1)))) + 1
    prompt = BILL_PROMPT + str(memory.get_chat_history(str(update.message.chat.id)))
    result = gemini.generate_content(prompt)
    if result is None:
        await context.bot.send_message(chat_id=update.message.chat.id, text="Maaf, gagal mencatat utang 😔")
        return
    try:
        data = _parse_json(result.text)
        parsed_data = parse_response(data)
    except (json.JSONDecodeError, KeyError, ValueError):
        await context.bot.send_message(chat_id=update.message.chat.id, text="Maaf, gagal mencatat utang 😔")
        return
    for row in parsed_data:
        worksheet.insert_row(row, first_empty_row)
    message = f"Catatan utang berhasil diupdate!! silakan periksa link berikut: https://docs.google.com/spreadsheets/d/{sheet_id}/edit !"
    await context.bot.send_message(chat_id=update.message.chat.id, text=message)
    memory.store_message(chatroom_id=str(update.message.chat.id), message=f"{config.BOT_NAME}: {message}")
    return
