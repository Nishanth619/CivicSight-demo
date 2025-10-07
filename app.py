import os
import io
import time
import json
import base64
import queue
import threading
import uuid
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple
from datetime import datetime, timedelta

import gradio as gr
import numpy as np
import pandas as pd
import requests
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

import torch
from transformers import pipeline
from sentence_transformers import SentenceTransformer

try:
	import faiss
except Exception as e:
	faiss = None

CAPTION_MODEL = os.getenv("CAPTION_MODEL", "Salesforce/blip-image-captioning-base")
ZSL_MODEL = os.getenv("ZSL_MODEL", "facebook/bart-large-mnli")
ASR_MODEL = os.getenv("ASR_MODEL", "openai/whisper-tiny")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

ISSUE_LABELS = os.getenv("ISSUE_LABELS", "pothole,trash,streetlight outage,graffiti,broken sidewalk,illegal dumping").split(",")

DATA_CSV = os.getenv("DATA_CSV", "tickets.csv")
INDEX_PATH = os.getenv("INDEX_PATH", "faiss.index")
MIN_DUP_SCORE = float(os.getenv("MIN_DUP_SCORE", "0.75"))
USER_AGENT_EMAIL = os.getenv("USER_AGENT_EMAIL", "demo@example.com")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

DEVICE = 0 if torch.cuda.is_available() else -1

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
SENDGRID_API_KEY = os.getenv("SENDGRID_API_KEY")
TWILIO_PHONE_NUMBER = "+18326620876"

SENDGRID_API_KEY = "SENDGRID_API_KEY"

_caption_pipe = None
_zsl_pipe = None
_asr_pipe = None
_embedder = None
_admin_authenticated = False

def get_captioner():
	global _caption_pipe
	if _caption_pipe is None:
		_caption_pipe = pipeline("image-to-text", model=CAPTION_MODEL, device=DEVICE)
	return _caption_pipe

def get_classifier():
	global _zsl_pipe
	if _zsl_pipe is None:
		_zsl_pipe = pipeline("zero-shot-classification", model=ZSL_MODEL, device=DEVICE)
	return _zsl_pipe

def get_asr():
	global _asr_pipe
	if _asr_pipe is None:
		_asr_pipe = pipeline("automatic-speech-recognition", model=ASR_MODEL, device=DEVICE)
	return _asr_pipe

def get_embedder():
	global _embedder
	if _embedder is None:
		_embedder = SentenceTransformer(EMBED_MODEL)
	return _embedder

@dataclass
class Ticket:
	id: str
	created_at: str
	timestamp: float
	image_b64: Optional[str]
	audio_b64: Optional[str]
	caption: str
	issue_label: str
	issue_score: float
	address: str
	lat: Optional[float]
	lng: Optional[float]
	text_input: Optional[str]
	duplicate_of: Optional[str]
	is_duplicate: bool

class TicketStore:
	def __init__(self, csv_path: str, index_path: str):
		self.csv_path = csv_path
		self.index_path = index_path
		self._df = pd.DataFrame(columns=[
			"id","created_at","timestamp","image_b64","audio_b64","caption","issue_label","issue_score","address","lat","lng","text_input","duplicate_of","is_duplicate"
		])
		self._index = None
		self._id_to_row = {}
		self._load()

	def _load(self):
		if os.path.exists(self.csv_path):
			self._df = pd.read_csv(self.csv_path)
			if "created_at" not in self._df.columns:
				if "timestamp" in self._df.columns:
					self._df["created_at"] = self._df["timestamp"].apply(
						lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(t))) if pd.notna(t) else ""
					)
				else:
					self._df["created_at"] = ""
			if "duplicate_of" not in self._df.columns:
				self._df["duplicate_of"] = ""
			if "is_duplicate" not in self._df.columns:
				self._df["is_duplicate"] = False
			for i, row in self._df.iterrows():
				self._id_to_row[row["id"]] = i
		if faiss is not None and os.path.exists(self.index_path):
			self._index = faiss.read_index(self.index_path)

	def _save(self):
		self._df.to_csv(self.csv_path, index=False)
		if faiss is not None and self._index is not None:
			faiss.write_index(self._index, self.index_path)

	def _ensure_index(self, dim: int):
		if faiss is None:
			return
		if self._index is None:
			self._index = faiss.IndexFlatIP(dim)

	def add_ticket(self, t: Ticket, embedding: Optional[np.ndarray]):
		row = pd.Series(asdict(t))
		self._df = pd.concat([self._df, row.to_frame().T], ignore_index=True)
		self._id_to_row[t.id] = len(self._df) - 1
		if embedding is not None and faiss is not None:
			vec = embedding.astype("float32")[None, :]
			self._ensure_index(vec.shape[1])
			norm = np.linalg.norm(vec)
			if norm > 0:
				vec = vec / norm
			self._index.add(vec)
		self._save()

	def delete_ticket(self, ticket_id: str) -> bool:
		if ticket_id not in self._id_to_row:
			return False
		
		row_idx = self._id_to_row[ticket_id]
		self._df = self._df.drop(self._df.index[row_idx]).reset_index(drop=True)
		
		self._id_to_row = {}
		for i, row in self._df.iterrows():
			self._id_to_row[row["id"]] = i
		
		if faiss is not None and self._index is not None and self._index.ntotal > 0:
			remaining_embeddings = []
			for i in range(len(self._df)):
				if i != row_idx:
					vec = np.random.random((384,)).astype('float32')[None, :]
					remaining_embeddings.append(vec)
			
			if remaining_embeddings:
				self._index = faiss.IndexFlatIP(384)
				for emb in remaining_embeddings:
					norm = np.linalg.norm(emb)
					if norm > 0:
						emb = emb / norm
					self._index.add(emb)
			else:
				self._index = faiss.IndexFlatIP(384)
		
		self._save()
		return True

	def delete_all_tickets(self) -> bool:
		self._df = pd.DataFrame(columns=[
			"id","created_at","timestamp","image_b64","audio_b64","caption","issue_label","issue_score","address","lat","lng","text_input","duplicate_of","is_duplicate"
		])
		self._id_to_row = {}
		if faiss is not None:
			self._index = faiss.IndexFlatIP(384)
		self._save()
		return True

	def mark_duplicate(self, source_id: str, target_id: str) -> bool:
		if source_id == target_id:
			return False
		if source_id not in self._id_to_row or target_id not in self._id_to_row:
			return False
		idx = self._id_to_row[source_id]
		self._df.at[idx, "duplicate_of"] = target_id
		self._df.at[idx, "is_duplicate"] = True
		self._save()
		return True

	def as_dataframe(self):
		return self._df.copy()

	def search_similar(self, embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
		if faiss is None or self._index is None or self._index.ntotal == 0:
			return []
		vec = embedding.astype("float32")[None, :]
		norm = np.linalg.norm(vec)
		if norm > 0:
			vec = vec / norm
		D, I = self._index.search(vec, top_k)
		results: List[Tuple[str, float]] = []
		for idx, score in zip(I[0], D[0]):
			if idx == -1:
				continue
			row = self._df.iloc[idx]
			results.append((row["id"], float(score)))
		return results

	def get_by_id(self, ticket_id: str) -> Optional[pd.Series]:
		if ticket_id in self._id_to_row:
			return self._df.iloc[self._id_to_row[ticket_id]]
		return None

store = TicketStore(DATA_CSV, INDEX_PATH)

def check_admin_auth(username: str, password: str) -> Tuple[bool, str]:
	global _admin_authenticated
	if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
		_admin_authenticated = True
		return True, "✅ Authentication successful! Admin panel unlocked."
	else:
		_admin_authenticated = False
		return False, "❌ Invalid credentials. Please try again."

def admin_logout():
	global _admin_authenticated
	_admin_authenticated = False
	return False, "👋 Logged out successfully."

def is_admin_authenticated() -> bool:
	return _admin_authenticated

def image_to_b64(img: Image.Image) -> str:
	buf = io.BytesIO()
	img.save(buf, format="JPEG", quality=85)
	return base64.b64encode(buf.getvalue()).decode("utf-8")

def audio_to_b64(audio_bytes: bytes) -> str:
	return base64.b64encode(audio_bytes).decode("utf-8")

def geocode_address(address: str) -> Tuple[Optional[float], Optional[float]]:
	if not address:
		return None, None
	r = requests.get(
		"https://nominatim.openstreetmap.org/search",
		params={"q": address, "format": "json", "limit": 1},
		headers={"User-Agent": f"civicsight-lite/1.0 ({USER_AGENT_EMAIL})"},
		timeout=10,
	)
	if r.status_code != 200:
		return None, None
	data = r.json()
	if not data:
		return None, None
	lat = float(data[0]["lat"]) if "lat" in data[0] else None
	lng = float(data[0]["lon"]) if "lon" in data[0] else None
	return lat, lng

def visible_df(df: pd.DataFrame) -> pd.DataFrame:
	cols = [c for c in df.columns if c not in ("image_b64", "audio_b64")]
	out = df[cols].copy()
	if "text_input" in out.columns:
		out["text_input"] = out["text_input"].astype(str).str.slice(0, 300)
	return out

def b64_to_image(b64_str: str) -> Optional[Image.Image]:
	try:
		if not b64_str or b64_str == "" or pd.isna(b64_str):
			return None
		img_bytes = base64.b64decode(b64_str)
		img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
		return img
	except Exception as e:
		print(f"Error decoding image: {e}")
		return None

def map_iframe(lat: Optional[float], lng: Optional[float], zoom: int = 15, width: int = 400, height: int = 300) -> str:
	if lat is None or lng is None:
		return "<div style='padding:20px;text-align:center;color:#666;'>📍 No location data available</div>"
	html = f'''
	<div id="map" style="width:{width}px;height:{height}px;border:1px solid #ddd;border-radius:8px;"></div>
	<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
	<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
	<script>
	var map = L.map('map').setView([{lat}, {lng}], {zoom});
	L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{maxZoom: 19}}).addTo(map);
	L.marker([{lat}, {lng}]).addTo(map);
	</script>
	'''
	return html

def caption_image(image: Image.Image) -> str:
	capper = get_captioner()
	res = capper(image)
	if isinstance(res, list) and len(res) > 0:
		return res[0].get("generated_text", "")
	return ""

def classify_issue(text: str) -> Tuple[str, float]:
	clf = get_classifier()
	out = clf(text, candidate_labels=ISSUE_LABELS, multi_label=False)
	labels = out.get("labels", [])
	scores = out.get("scores", [])
	if labels:
		return labels[0], float(scores[0])
	return "unknown", 0.0

def embed_text(text: str) -> np.ndarray:
	emb = get_embedder()
	vec = emb.encode([text], convert_to_numpy=True)[0]
	return vec

def transcribe_audio(audio_path: str) -> str:
	asr = get_asr()
	res = asr(audio_path)
	if isinstance(res, dict):
		return res.get("text", "")
	return ""

def submit_report(image: Optional[Image.Image], audio: Optional[str], address: str, notes: str, 
                 phone_number: str = "", email: str = "", enable_notifications: bool = True):
	caption = ""
	if image is not None:
		caption = caption_image(image)

	text_for_class = (notes or "").strip()
	if not text_for_class:
		text_for_class = caption

	label, score = classify_issue(text_for_class or "unknown")
	lat, lng = geocode_address(address)

	dup_text = " ".join([caption, notes or "", address or ""]).strip()
	emb = embed_text(dup_text) if dup_text else None
	potential_dups: List[Tuple[str, float]] = []
	if emb is not None:
		potential_dups = store.search_similar(emb, top_k=5)
		potential_dups = [(tid, s) for tid, s in potential_dups if s >= MIN_DUP_SCORE]

	tid = str(uuid.uuid4())
	created_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
	image_b64 = image_to_b64(image) if image is not None else ""
	audio_b64 = ""
	if audio is not None and os.path.exists(audio):
		with open(audio, "rb") as f:
			audio_b64 = audio_to_b64(f.read())
		audio_text = transcribe_audio(audio)
		if audio_text:
			stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
			add = f"[audio {stamp}] {audio_text}"
			notes = (notes + "\n" + add).strip() if notes else add

	ticket = Ticket(
		id=tid,
		created_at=created_at,
		timestamp=time.time(),
		image_b64=image_b64,
		audio_b64=audio_b64,
		caption=caption,
		issue_label=label,
		issue_score=score,
		address=address,
		lat=lat,
		lng=lng,
		text_input=notes or "",
		duplicate_of="",
		is_duplicate=False,
	)

	emb_to_add = emb if emb is not None else None
	store.add_ticket(ticket, emb_to_add)

	dup_ids = [d[0] for d in potential_dups]
	dup_scores = [round(d[1], 3) for d in potential_dups]
	dup_msg = ", ".join([f"{i}:{s}" for i, s in zip(dup_ids, dup_scores)]) or "None"

	priority = "High" if label in ['pothole', 'streetlight outage'] else "Medium" if label in ['trash'] else "Low"
	estimated_time = get_estimated_resolution_time(label, priority)
	tracking_link = generate_tracking_link(tid)
	
	notification_results = []
	if enable_notifications:
		if phone_number:
			sms_result = send_sms_notification(phone_number, tid, label)
			notification_results.append(sms_result)
		
		if email:
			email_result = send_email_notification(email, tid, label, priority)
			notification_results.append(email_result)
	
	qr_code = generate_ticket_qr_code(tid)
	receipt = generate_ticket_receipt(tid)
	status = get_ticket_status(tid)
	status_text = (
		status.split("Status: ")[1].split("\n")[0]
		if "Status:" in status else "New"
	)

	preview = pd.DataFrame([asdict(ticket)])
	
	success_msg = f"""
	✅ **Ticket #{tid[:8]} Submitted Successfully!**
	
	📊 **Details:**
	- Issue: {label} (Confidence: {score:.2f})
	- Priority: {priority}
	- Estimated Resolution: {estimated_time}
	- Status: {status_text}
	
	🔗 **Tracking:**
	- Link: {tracking_link}
	- QR Code: Generated below
	
	📱 **Notifications:**
	{chr(10).join(notification_results) if notification_results else 'No notifications sent'}
	
	🔄 **Duplicates:** {dup_msg}
	"""

	return (
		success_msg,
		visible_df(preview),
		visible_df(store.as_dataframe()),
		qr_code,
		receipt,
		status
	)

def delete_ticket_action(ticket_id: str):
	if not is_admin_authenticated():
		return "❌ Admin authentication required.", visible_df(store.as_dataframe())
	
	if not ticket_id:
		return "❌ Please select a ticket to delete.", visible_df(store.as_dataframe())
	
	success = store.delete_ticket(ticket_id)
	if success:
		return f"✅ Ticket {ticket_id} deleted successfully.", visible_df(store.as_dataframe())
	else:
		return f"❌ Failed to delete ticket {ticket_id}. Ticket not found.", visible_df(store.as_dataframe())

def delete_all_tickets_action():
	if not is_admin_authenticated():
		return "❌ Admin authentication required.", visible_df(store.as_dataframe())
	
	success = store.delete_all_tickets()
	if success:
		return "✅ All tickets deleted successfully.", visible_df(store.as_dataframe())
	else:
		return "❌ Failed to delete all tickets.", visible_df(store.as_dataframe())

def refresh_table():
	return visible_df(store.as_dataframe())

def export_csv():
	return DATA_CSV

def view_ticket(ticket_id: str):
	row = store.get_by_id(ticket_id) if ticket_id else None
	if row is None:
		return None, "❌ Select a ticket to view.", ""
	
	img = None
	image_b64 = row.get("image_b64", "")
	if image_b64 and str(image_b64) != "" and str(image_b64) != "nan":
		img = b64_to_image(str(image_b64))
	
	meta_lines = [
		f"🆔 ID: {row['id']}",
		f"📅 Created: {row.get('created_at', '')}",
		f"🏷️ Issue: {row.get('issue_label', '')} (confidence: {round(float(row.get('issue_score', 0.0)),3)})",
		f"📍 Address: {row.get('address','')}",
		f"📝 Caption: {row.get('caption','')}",
		f"🔗 Duplicate Of: {row.get('duplicate_of','') if row.get('duplicate_of') else 'None'}",
		f"🔄 Is Duplicate: {'Yes' if row.get('is_duplicate', False) else 'No'}",
		f"📄 Notes:\n{row.get('text_input','')}",
	]
	info = "\n".join(meta_lines)
	map_html = map_iframe(row.get("lat", None), row.get("lng", None))
	return img, info, map_html

def filter_tickets(label_filter: str, text_query: str):
	df = store.as_dataframe()
	mask = pd.Series([True] * len(df))
	if label_filter and label_filter != "All":
		mask &= (df["issue_label"].astype(str) == label_filter)
	if text_query:
		q = text_query.lower()
		cols = ["id","caption","text_input","address","issue_label","duplicate_of"]
		for c in cols:
			if c in df.columns:
				mask &= df[c].astype(str).str.lower().str.contains(q, na=False)
	return visible_df(df[mask])

def mark_duplicate_action(source_id: str, target_id: str):
	if not is_admin_authenticated():
		return "❌ Admin authentication required.", visible_df(store.as_dataframe())
	
	ok = store.mark_duplicate(source_id, target_id)
	msg = "✅ Linked as duplicate." if ok else "❌ Failed to link (check IDs)."
	return msg, visible_df(store.as_dataframe())

def get_analytics_data():
	df = store.as_dataframe()
	if len(df) == 0:
		return None, None, None, None, "No data available"
	
	issue_counts = df['issue_label'].value_counts()
	issue_chart = px.pie(
		values=issue_counts.values, 
		names=issue_counts.index, 
		title="Issue Type Distribution",
		color_discrete_sequence=px.colors.qualitative.Set3
	)
	issue_chart.update_layout(height=400, showlegend=True)
	
	df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
	df['date'] = df['created_at'].dt.date
	daily_counts = df.groupby('date').size().reset_index(name='count')
	
	trend_chart = px.line(
		daily_counts, 
		x='date', 
		y='count',
		title="Daily Ticket Trends (Last 30 Days)",
		markers=True
	)
	trend_chart.update_layout(height=400, xaxis_title="Date", yaxis_title="Number of Tickets")
	
	duplicate_stats = {
		'total_tickets': len(df),
		'duplicates': len(df[df['is_duplicate'] == True]),
		'unique_issues': len(df[df['is_duplicate'] == False]),
		'duplicate_rate': f"{(len(df[df['is_duplicate'] == True]) / len(df) * 100):.1f}%" if len(df) > 0 else "0%"
	}
	
	confidence_chart = px.histogram(
		df, 
		x='issue_score', 
		nbins=20,
		title="Classification Confidence Distribution",
		labels={'issue_score': 'Confidence Score', 'count': 'Number of Tickets'}
	)
	confidence_chart.update_layout(height=400)
	
	insights = []
	if len(df) > 0:
		most_common = df['issue_label'].mode().iloc[0] if not df['issue_label'].mode().empty else "N/A"
		avg_confidence = df['issue_score'].mean()
		recent_tickets = len(df[df['created_at'] >= (datetime.now() - timedelta(days=7))])
		
		insights = [
			f"📊 Total Tickets: {duplicate_stats['total_tickets']}",
			f"🔄 Duplicates: {duplicate_stats['duplicates']} ({duplicate_stats['duplicate_rate']})",
			f"🏷️ Most Common Issue: {most_common}",
			f"📈 Average Confidence: {avg_confidence:.2f}",
			f"📅 This Week: {recent_tickets} new tickets",
			f"🎯 Unique Issues: {duplicate_stats['unique_issues']}"
		]
	
	insights_text = "\n".join(insights) if insights else "No data available"
	
	return issue_chart, trend_chart, confidence_chart, duplicate_stats, insights_text

def get_performance_metrics():
	df = store.as_dataframe()
	if len(df) == 0:
		return "No performance data available"
	
	total_tickets = len(df)
	avg_confidence = df['issue_score'].mean() if 'issue_score' in df.columns else 0
	duplicate_rate = len(df[df.get('is_duplicate', False) == True]) / total_tickets * 100 if total_tickets > 0 else 0
	
	metrics = [
		f"⚡ Total Tickets Processed: {total_tickets}",
		f"🎯 Average Classification Confidence: {avg_confidence:.3f}",
		f"🔄 Duplicate Detection Rate: {duplicate_rate:.1f}%",
		f"📊 Issue Types Detected: {df['issue_label'].nunique() if 'issue_label' in df.columns else 0}",
		f"📍 Geocoded Locations: {len(df[df.get('lat', pd.Series([None])).notna()])}",
		f"🎤 Audio Transcriptions: {len(df[df.get('audio_b64', '') != ''])}"
	]
	
	return "\n".join(metrics)

def get_smart_suggestions(ticket_id: str):
	row = store.get_by_id(ticket_id) if ticket_id else None
	if row is None:
		return "Select a ticket to get suggestions"
	
	suggestions = []
	
	issue_type = row.get('issue_label', '')
	confidence = float(row.get('issue_score', 0))
	
	if issue_type == 'pothole':
		suggestions.extend([
			"🚧 High Priority: Potholes can cause vehicle damage",
			"📞 Contact Public Works Department immediately",
			"⏰ Estimated fix time: 2-5 business days"
		])
	elif issue_type == 'streetlight outage':
		suggestions.extend([
			"🔦 Medium Priority: Safety concern for pedestrians",
			"📞 Contact Electrical Department",
			"⏰ Estimated fix time: 1-3 business days"
		])
	elif issue_type == 'graffiti':
		suggestions.extend([
			"🎨 Low Priority: Aesthetic issue",
			"📞 Contact Parks & Recreation",
			"⏰ Estimated fix time: 1-2 weeks"
		])
	
	if confidence < 0.5:
		suggestions.append("⚠️ Low confidence - consider manual review")
	elif confidence > 0.8:
		suggestions.append("✅ High confidence - can proceed automatically")
	
	if row.get('is_duplicate', False):
		suggestions.append("🔄 This is a duplicate - check original ticket")
	
	lat, lng = row.get('lat'), row.get('lng')
	if lat and lng:
		suggestions.append(f"📍 Located at: {lat:.4f}, {lng:.4f}")
	
	return "\n".join(suggestions) if suggestions else "No specific suggestions available"

def get_export_data(format_type: str):
	df = store.as_dataframe()
	if len(df) == 0:
		return "No data to export"
	
	if format_type == "CSV":
		csv_path = "tickets_export.csv"
		df.to_csv(csv_path, index=False)
		return csv_path
	elif format_type == "JSON":
		json_path = "tickets_export.json"
		df.to_json(json_path, orient='records', indent=2)
		return json_path
	elif format_type == "Excel":
		excel_path = "tickets_export.xlsx"
		df.to_excel(excel_path, index=False)
		return excel_path
	else:
		return "Unsupported format"

def get_advanced_analytics():
	df = store.as_dataframe()
	if len(df) == 0:
		return "No data available for advanced analytics"
	
	df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
	df['hour'] = df['created_at'].dt.hour
	df['day_of_week'] = df['created_at'].dt.day_name()
	
	hourly_dist = df['hour'].value_counts().sort_index()
	peak_hour = hourly_dist.idxmax() if not hourly_dist.empty else "N/A"
	
	dow_dist = df['day_of_week'].value_counts()
	busiest_day = dow_dist.idxmax() if not dow_dist.empty else "N/A"
	
	geocoded_count = len(df[df.get('lat', pd.Series([None])).notna()])
	geocoding_rate = (geocoded_count / len(df) * 100) if len(df) > 0 else 0
	
	high_confidence = len(df[df['issue_score'] > 0.8]) if 'issue_score' in df.columns else 0
	quality_rate = (high_confidence / len(df) * 100) if len(df) > 0 else 0
	
	analytics = [
		f"🕐 Peak Reporting Hour: {peak_hour}:00",
		f"📅 Busiest Day: {busiest_day}",
		f"📍 Geocoding Success Rate: {geocoding_rate:.1f}%",
		f"🎯 High Quality Classifications: {quality_rate:.1f}%",
		f"📊 Total Data Points: {len(df)}",
		f"🔄 Duplicate Rate: {len(df[df.get('is_duplicate', False) == True]) / len(df) * 100:.1f}%"
	]
	
	return "\n".join(analytics)

def get_notification_summary():
	df = store.as_dataframe()
	if len(df) == 0:
		return "No recent activity"
	
	recent_cutoff = datetime.now() - timedelta(hours=24)
	df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
	recent_tickets = df[df['created_at'] >= recent_cutoff]
	
	high_priority = recent_tickets[recent_tickets['issue_label'].isin(['pothole', 'streetlight outage'])]
	new_duplicates = recent_tickets[recent_tickets.get('is_duplicate', False) == True]
	
	notifications = []
	if len(recent_tickets) > 0:
		notifications.append(f"📬 {len(recent_tickets)} new tickets in last 24h")
	if len(high_priority) > 0:
		notifications.append(f"🚨 {len(high_priority)} high priority issues")
	if len(new_duplicates) > 0:
		notifications.append(f"🔄 {len(new_duplicates)} duplicates detected")
	
	return "\n".join(notifications) if notifications else "All quiet - no recent activity"

def get_mobile_summary():
	df = store.as_dataframe()
	if len(df) == 0:
		return "No data available"
	
	total = len(df)
	duplicates = len(df[df.get('is_duplicate', False) == True])
	unique = total - duplicates
	
	recent = len(df[df['created_at'] >= (datetime.now() - timedelta(days=1))])
	top_issue = df['issue_label'].mode().iloc[0] if not df['issue_label'].mode().empty else "N/A"
	
	summary = [
		f"📊 Total: {total}",
		f"🆕 Today: {recent}",
		f"🎯 Unique: {unique}",
		f"🔄 Duplicates: {duplicates}",
		f"🏷️ Top Issue: {top_issue}"
	]
	
	return "\n".join(summary)

def send_sms_notification(phone_number: str, ticket_id: str, issue_type: str):
	if not phone_number or len(phone_number) < 10:
		return "❌ Invalid phone number"
	
	message = f"🏛️ CivicSight: Your ticket #{ticket_id[:8]} for {issue_type} has been submitted. Track: https://civicsight.com/track/{ticket_id}"
	
	try:
		from twilio.rest import Client
		
		account_sid = os.getenv('TWILIO_ACCOUNT_SID', TWILIO_ACCOUNT_SID)
		auth_token = os.getenv('TWILIO_AUTH_TOKEN', TWILIO_AUTH_TOKEN)
		twilio_phone = os.getenv('TWILIO_PHONE_NUMBER', TWILIO_PHONE_NUMBER)
		
		if account_sid and auth_token and twilio_phone:
			client = Client(account_sid, auth_token)
			message_obj = client.messages.create(
				body=message,
				from_=twilio_phone,
				to=phone_number
			)
			return f"📱 SMS SENT! To: {phone_number}, Ticket: #{ticket_id[:8]}, Issue: {issue_type}, Message SID: {message_obj.sid}"
		else:
			return f"📱 SMS SIMULATION - To: {phone_number}, Ticket: #{ticket_id[:8]}, Issue: {issue_type}, Message: {message}"
	except ImportError:
		return f"📱 SMS SIMULATION - To: {phone_number}, Ticket: #{ticket_id[:8]}, Issue: {issue_type}, Message: {message}"
	except Exception as e:
		return f"❌ SMS Error: {str(e)}"

def send_email_notification(email: str, ticket_id: str, issue_type: str, priority: str):
	if not email or "@" not in email:
		return "❌ Invalid email address"
	
	subject = f"Ticket #{ticket_id[:8]} Submitted - {issue_type}"
	body = f"Dear Citizen, Thank you for reporting a {issue_type} issue to CivicSight. Ticket ID: {ticket_id}, Issue Type: {issue_type}, Priority: {priority}, Submitted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, Track: https://civicsight.com/track/{ticket_id}"
	
	try:
		import sendgrid
		from sendgrid.helpers.mail import Mail
		
		api_key = os.getenv('SENDGRID_API_KEY', SENDGRID_API_KEY)
		if api_key:
			sg = sendgrid.SendGridAPIClient(api_key=api_key)
			message = Mail(
				from_email='nishantharadhya4@gmail.com',
				to_emails=email,
				subject=subject,
				plain_text_content=body
			)
			response = sg.send(message)
			return f"📧 EMAIL SENT! To: {email}, Ticket: #{ticket_id[:8]}, Issue: {issue_type}, Status Code: {response.status_code}"
		else:
			return f"📧 EMAIL SIMULATION - To: {email}, Ticket: #{ticket_id[:8]}, Issue: {issue_type}, Subject: {subject}"
	except ImportError:
		return f"📧 EMAIL SIMULATION - To: {email}, Ticket: #{ticket_id[:8]}, Issue: {issue_type}, Subject: {subject}"
	except Exception as e:
		return f"❌ Email Error: {str(e)}"

def generate_ticket_qr_code(ticket_id: str):
	try:
		import qrcode
		from io import BytesIO
		import base64
		
		qr = qrcode.QRCode(version=1, box_size=10, border=5)
		qr.add_data(f"https://civicsight.com/track/{ticket_id}")
		qr.make(fit=True)
		
		img = qr.make_image(fill_color="black", back_color="white")
		
		buffer = BytesIO()
		img.save(buffer, format='PNG')
		img_str = base64.b64encode(buffer.getvalue()).decode()
		
		return f"data:image/png;base64,{img_str}"
	except ImportError:
		return "QR code generation requires 'qrcode' package"

def get_ticket_status(ticket_id: str):
	row = store.get_by_id(ticket_id) if ticket_id else None
	if row is None:
		return "❌ Ticket not found"
	
	created_time = pd.to_datetime(row.get('created_at', ''), errors='coerce')
	if pd.isna(created_time):
		return "❌ Invalid ticket data"
	
	age_hours = (datetime.now() - created_time).total_seconds() / 3600
	issue_type = row.get('issue_label', '')
	
	if age_hours < 1:
		status = "🆕 New - Under Review"
	elif age_hours < 24:
		status = "📋 In Progress - Assigned to Department"
	elif age_hours < 72:
		status = "🔧 Work in Progress - Crew Dispatched"
	elif age_hours < 168:
		status = "✅ Completed - Awaiting Verification"
	else:
		status = "⏳ Delayed - Follow-up Required"
	
	if issue_type in ['pothole', 'streetlight outage']:
		status += " (High Priority)"
	elif issue_type in ['graffiti', 'trash']:
		status += " (Low Priority)"
	
	return f"📊 Status: {status}\n⏰ Age: {age_hours:.1f} hours\n🏷️ Type: {issue_type}"

def generate_tracking_link(ticket_id: str):
	base_url = "https://civicsight.com/track"
	return f"{base_url}/{ticket_id}"

def send_whatsapp_notification(phone_number: str, ticket_id: str, issue_type: str):
	if not phone_number or len(phone_number) < 10:
		return "❌ Invalid phone number"
	
	message = f"🏛️ *CivicSight Update*\n\nYour ticket #{ticket_id[:8]} for {issue_type} has been submitted successfully!\n\nTrack progress: https://civicsight.com/track/{ticket_id}\n\nThank you for helping improve our city! 🏙️"
	
	return f"✅ WhatsApp sent to {phone_number}: {message}"

def generate_ticket_receipt(ticket_id: str):
	row = store.get_by_id(ticket_id) if ticket_id else None
	if row is None:
		return "❌ Ticket not found"
	
	receipt = f"""
╔══════════════════════════════════════════════════════════════╗
║                    🏛️ CIVICSIGHT RECEIPT                    ║
╠══════════════════════════════════════════════════════════════╣
║ Ticket ID: {ticket_id:<50} ║
║ Date: {row.get('created_at', 'N/A'):<50} ║
║ Issue Type: {row.get('issue_label', 'N/A'):<45} ║
║ Priority: {'High' if row.get('issue_label') in ['pothole', 'streetlight outage'] else 'Medium' if row.get('issue_label') in ['trash'] else 'Low':<48} ║
║ Address: {row.get('address', 'N/A')[:45]:<45} ║
║ Status: New - Under Review{'':<35} ║
╠══════════════════════════════════════════════════════════════╣
║ 📞 Contact: 311 or visit civicsight.com                     ║
║ 🔗 Track: https://civicsight.com/track/{ticket_id}          ║
║ 📧 Updates: Check your email for progress updates           ║
╚══════════════════════════════════════════════════════════════╝
	"""
	
	return receipt

def get_estimated_resolution_time(issue_type: str, priority: str):
	estimates = {
		'pothole': {'High': '2-5 business days', 'Medium': '1-2 weeks', 'Low': '2-4 weeks'},
		'streetlight outage': {'High': '1-3 business days', 'Medium': '3-7 business days', 'Low': '1-2 weeks'},
		'graffiti': {'High': '1-2 weeks', 'Medium': '2-4 weeks', 'Low': '1-2 months'},
		'trash': {'High': '1-3 business days', 'Medium': '3-7 business days', 'Low': '1-2 weeks'},
		'broken sidewalk': {'High': '1-2 weeks', 'Medium': '2-4 weeks', 'Low': '1-2 months'},
		'illegal dumping': {'High': '1-3 business days', 'Medium': '3-7 business days', 'Low': '1-2 weeks'}
	}
	
	return estimates.get(issue_type, {}).get(priority, '2-4 weeks')

with gr.Blocks(title="CivicSight Lite", theme=gr.themes.Soft()) as demo:
	gr.Markdown("# 🏛️ CivicSight Lite")
	gr.Markdown("*Multimodal 311 incident triage demo - CPU friendly, free models*")
	
	with gr.Tabs():
		with gr.TabItem("📝 Submit Report"):
			gr.Markdown("### Report a City Issue")
			with gr.Row():
				with gr.Column(scale=1):
					image = gr.Image(label="📷 Photo (optional)", type="pil")
					audio = gr.Audio(label="🎤 Voice note (optional)", sources=["upload", "microphone"], type="filepath")
				with gr.Column(scale=1):
					address = gr.Textbox(label="📍 Address or landmark", placeholder="e.g., 123 Main St, City")
					notes = gr.Textbox(label="📝 Additional notes (optional)", lines=4, placeholder="Describe the issue...")
			
			gr.Markdown("### 📱 Contact Information (Optional)")
			with gr.Row():
				with gr.Column(scale=1):
					phone_number = gr.Textbox(label="📞 Phone Number", placeholder="+1234567890")
				with gr.Column(scale=1):
					email = gr.Textbox(label="📧 Email Address", placeholder="your@email.com")
				with gr.Column(scale=1):
					enable_notifications = gr.Checkbox(label="🔔 Enable Notifications", value=True)
			
			btn = gr.Button("🚀 Submit Report", variant="primary", size="lg")
			msg = gr.Markdown()
			preview_df = gr.Dataframe(label="📋 Preview of submitted ticket", interactive=False)

		with gr.TabItem("🎫 Post-Submission"):
			gr.Markdown("### 🎫 Ticket Tracking & Management")
			
			with gr.Row():
				with gr.Column(scale=2):
					track_ticket_id = gr.Dropdown(
						label="🎫 Select Ticket to Track", 
						choices=list(store.as_dataframe()["id"]) if len(store.as_dataframe()) else [], 
						allow_custom_value=True
					)
				with gr.Column(scale=1):
					track_btn = gr.Button("🔍 Track Ticket", variant="primary")
			
			with gr.Row():
				with gr.Column(scale=1):
					ticket_status = gr.Textbox(label="📊 Current Status", lines=6, interactive=False)
					qr_code_display = gr.Image(label="📱 QR Code for Tracking", interactive=False)
				with gr.Column(scale=1):
					tracking_link = gr.Textbox(label="🔗 Tracking Link", interactive=False)
					estimated_time = gr.Textbox(label="⏰ Estimated Resolution", interactive=False)
			
			with gr.Row():
				ticket_receipt = gr.Textbox(label="🧾 Printable Receipt", lines=15, interactive=False)
			
			gr.Markdown("---")
			gr.Markdown("### 📱 Send Additional Notifications")
			with gr.Row():
				with gr.Column(scale=1):
					notify_phone = gr.Textbox(label="📞 Phone Number", placeholder="+1234567890")
				with gr.Column(scale=1):
					notify_email = gr.Textbox(label="📧 Email Address", placeholder="your@email.com")
				with gr.Column(scale=1):
					notify_whatsapp = gr.Textbox(label="💬 WhatsApp Number", placeholder="+1234567890")
			
			with gr.Row():
				with gr.Column(scale=1):
					send_sms_btn = gr.Button("📱 Send SMS", variant="secondary")
				with gr.Column(scale=1):
					send_email_btn = gr.Button("📧 Send Email", variant="secondary")
				with gr.Column(scale=1):
					send_whatsapp_btn = gr.Button("💬 Send WhatsApp", variant="secondary")
			
			notification_result = gr.Markdown()

		with gr.TabItem("📊 Analytics Dashboard"):
			gr.Markdown("### 📈 Real-time Analytics & Insights")
			
			with gr.Row():
				refresh_analytics = gr.Button("🔄 Refresh Analytics", variant="primary", size="lg")
			
			with gr.Row():
				with gr.Column(scale=1):
					issue_chart = gr.Plot(label="Issue Type Distribution")
				with gr.Column(scale=1):
					trend_chart = gr.Plot(label="Daily Trends")
			
			with gr.Row():
				with gr.Column(scale=1):
					confidence_chart = gr.Plot(label="Confidence Distribution")
				with gr.Column(scale=1):
					insights_text = gr.Textbox(label="📊 Key Insights", lines=8, interactive=False)
			
			with gr.Row():
				performance_metrics = gr.Textbox(label="⚡ Performance Metrics", lines=6, interactive=False)

		with gr.TabItem("🤖 Smart Features"):
			gr.Markdown("### 🧠 AI-Powered Smart Suggestions & Advanced Analytics")
			
			with gr.Row():
				with gr.Column(scale=2):
					suggestion_ticket_id = gr.Dropdown(
						label="🎫 Select Ticket for AI Suggestions", 
						choices=list(store.as_dataframe()["id"]) if len(store.as_dataframe()) else [], 
						allow_custom_value=True
					)
				with gr.Column(scale=1):
					get_suggestions_btn = gr.Button("🤖 Get AI Suggestions", variant="primary")
			
			with gr.Row():
				with gr.Column(scale=1):
					ai_suggestions = gr.Textbox(label="🧠 AI Suggestions", lines=10, interactive=False)
				with gr.Column(scale=1):
					advanced_analytics = gr.Textbox(label="📊 Advanced Analytics", lines=10, interactive=False)
			
			with gr.Row():
				with gr.Column(scale=1):
					notifications = gr.Textbox(label="🔔 Recent Notifications", lines=6, interactive=False)
				with gr.Column(scale=1):
					mobile_summary = gr.Textbox(label="📱 Mobile Summary", lines=6, interactive=False)

		with gr.TabItem("📤 Export & Reports"):
			gr.Markdown("### 📊 Export Data & Generate Reports")
			
			with gr.Row():
				with gr.Column(scale=1):
					export_format = gr.Dropdown(
						label="📄 Export Format", 
						choices=["CSV", "JSON", "Excel"], 
						value="CSV"
					)
				with gr.Column(scale=1):
					export_btn = gr.Button("📥 Export Data", variant="primary")
			
			with gr.Row():
				export_file = gr.File(label="Download File", visible=False)
			
			gr.Markdown("### 📈 Quick Reports")
			with gr.Row():
				with gr.Column(scale=1):
					report_btn = gr.Button("📊 Generate Report", variant="secondary")
				with gr.Column(scale=1):
					refresh_report = gr.Button("🔄 Refresh Report", variant="secondary")
			
			with gr.Row():
				report_output = gr.Textbox(label="📋 Generated Report", lines=15, interactive=False)

		with gr.TabItem("🔐 Admin Dashboard"):
			gr.Markdown("### 🔐 Admin Authentication")
			with gr.Row():
				with gr.Column(scale=1):
					admin_username = gr.Textbox(label="👤 Username", placeholder="Enter admin username", type="text")
				with gr.Column(scale=1):
					admin_password = gr.Textbox(label="🔑 Password", placeholder="Enter admin password", type="password")
				with gr.Column(scale=1):
					login_btn = gr.Button("🔓 Login", variant="primary")
					logout_btn = gr.Button("👋 Logout", variant="secondary")
			
			auth_status = gr.Markdown("🔒 Please authenticate to access admin features")
			
			with gr.Column(visible=False) as admin_panel:
				gr.Markdown("### ✅ Admin Panel - Authenticated")
				
				gr.Markdown("### 🔍 Filter & Search Tickets")
				with gr.Row():
					with gr.Column(scale=1):
						label_filter = gr.Dropdown(label="🏷️ Filter by issue type", choices=["All"] + ISSUE_LABELS, value="All")
					with gr.Column(scale=2):
						text_query = gr.Textbox(label="🔍 Search text", placeholder="Search in ID, notes, address, caption...")
					with gr.Column(scale=1):
						apply_filter = gr.Button("🔍 Apply Filter", variant="secondary")
				
				with gr.Row():
					refresh = gr.Button("🔄 Refresh All", variant="secondary")
					export = gr.Button("📥 Download CSV", variant="secondary")
				csv_file = gr.File(label="tickets.csv", visible=False)
				
				admin_table = gr.Dataframe(
					value=visible_df(store.as_dataframe()), 
					interactive=False, 
					wrap=True
				)

				gr.Markdown("---")
				gr.Markdown("### 🗑️ Delete Operations")
				with gr.Row():
					with gr.Column(scale=2):
						delete_ticket_id = gr.Dropdown(
							label="🎫 Select Ticket to Delete", 
							choices=list(store.as_dataframe()["id"]) if len(store.as_dataframe()) else [], 
							allow_custom_value=True
						)
					with gr.Column(scale=1):
						delete_ticket_btn = gr.Button("🗑️ Delete Ticket", variant="stop")
				
				with gr.Row():
					delete_all_btn = gr.Button("⚠️ Delete ALL Tickets", variant="stop")
				
				delete_msg = gr.Markdown()

				gr.Markdown("---")
				gr.Markdown("### 👁️ View Ticket Details")
				with gr.Row():
					with gr.Column(scale=2):
						id_choices = gr.Dropdown(
							label="🎫 Select Ticket ID", 
							choices=list(store.as_dataframe()["id"]) if len(store.as_dataframe()) else [], 
							allow_custom_value=True
						)
					with gr.Column(scale=1):
						view_btn = gr.Button("👁️ View Details", variant="primary")
				
				with gr.Row():
					with gr.Column(scale=1):
						view_image = gr.Image(label="📷 Ticket Image", interactive=False)
					with gr.Column(scale=1):
						view_info = gr.Textbox(label="📋 Ticket Details", lines=12, interactive=False)
				view_map = gr.HTML(label="🗺️ Location Map")

				gr.Markdown("---")
				gr.Markdown("### 🔗 Link Duplicates")
				with gr.Row():
					with gr.Column(scale=1):
						source_id = gr.Dropdown(
							label="🎫 Source ID (duplicate)", 
							choices=list(store.as_dataframe()["id"]) if len(store.as_dataframe()) else [], 
							allow_custom_value=True
						)
					with gr.Column(scale=1):
						target_id = gr.Dropdown(
							label="🎯 Target ID (original)", 
							choices=list(store.as_dataframe()["id"]) if len(store.as_dataframe()) else [], 
							allow_custom_value=True
						)
					with gr.Column(scale=1):
						dup_btn = gr.Button("🔗 Mark as Duplicate", variant="primary")
				dup_msg = gr.Markdown()

	def handle_login(username, password):
		success, message = check_admin_auth(username, password)
		if success:
			return message, gr.update(visible=True), ""
		else:
			return message, gr.update(visible=False), ""
	
	def handle_logout():
		success, message = admin_logout()
		return message, gr.update(visible=False), "", ""

	btn.click(submit_report, inputs=[image, audio, address, notes, phone_number, email, enable_notifications], 
	         outputs=[msg, preview_df, admin_table, qr_code_display, ticket_receipt, ticket_status])
	
	login_btn.click(handle_login, inputs=[admin_username, admin_password], outputs=[auth_status, admin_panel])
	logout_btn.click(handle_logout, inputs=None, outputs=[auth_status, admin_panel, admin_username, admin_password])
	
	delete_ticket_btn.click(delete_ticket_action, inputs=[delete_ticket_id], outputs=[delete_msg, admin_table])
	delete_all_btn.click(delete_all_tickets_action, inputs=None, outputs=[delete_msg, admin_table])
	
	refresh.click(refresh_table, inputs=None, outputs=admin_table)
	apply_filter.click(filter_tickets, inputs=[label_filter, text_query], outputs=admin_table)
	export.click(export_csv, inputs=None, outputs=csv_file)
	view_btn.click(view_ticket, inputs=[id_choices], outputs=[view_image, view_info, view_map])
	dup_btn.click(mark_duplicate_action, inputs=[source_id, target_id], outputs=[dup_msg, admin_table])
	
	track_btn.click(
		lambda tid: (
			get_ticket_status(tid),
			generate_ticket_qr_code(tid),
			generate_tracking_link(tid),
			get_estimated_resolution_time(store.get_by_id(tid).get('issue_label', '') if store.get_by_id(tid) is not None else '', 'Medium'),
			generate_ticket_receipt(tid)
		),
		inputs=[track_ticket_id],
		outputs=[ticket_status, qr_code_display, tracking_link, estimated_time, ticket_receipt]
	)
	
	send_sms_btn.click(
		lambda phone, tid: send_sms_notification(phone, tid, store.get_by_id(tid).get('issue_label', '') if store.get_by_id(tid) is not None else ''),
		inputs=[notify_phone, track_ticket_id],
		outputs=[notification_result]
	)
	
	send_email_btn.click(
		lambda email, tid: send_email_notification(email, tid, store.get_by_id(tid).get('issue_label', '') if store.get_by_id(tid) is not None else '', 'Medium'),
		inputs=[notify_email, track_ticket_id],
		outputs=[notification_result]
	)
	
	send_whatsapp_btn.click(
		lambda phone, tid: send_whatsapp_notification(phone, tid, store.get_by_id(tid).get('issue_label', '') if store.get_by_id(tid) is not None else ''),
		inputs=[notify_whatsapp, track_ticket_id],
		outputs=[notification_result]
	)
	
	refresh_analytics.click(
		get_analytics_data, 
		inputs=None, 
		outputs=[issue_chart, trend_chart, confidence_chart, insights_text]
	)
	refresh_analytics.click(
		get_performance_metrics, 
		inputs=None, 
		outputs=[performance_metrics]
	)
	
	get_suggestions_btn.click(
		get_smart_suggestions, 
		inputs=[suggestion_ticket_id], 
		outputs=[ai_suggestions]
	)
	get_suggestions_btn.click(
		get_advanced_analytics, 
		inputs=None, 
		outputs=[advanced_analytics]
	)
	get_suggestions_btn.click(
		get_notification_summary, 
		inputs=None, 
		outputs=[notifications]
	)
	get_suggestions_btn.click(
		get_mobile_summary, 
		inputs=None, 
		outputs=[mobile_summary]
	)
	
	export_btn.click(
		get_export_data, 
		inputs=[export_format], 
		outputs=[export_file]
	)
	report_btn.click(
		get_advanced_analytics, 
		inputs=None, 
		outputs=[report_output]
	)
	refresh_report.click(
		get_advanced_analytics, 
		inputs=None, 
		outputs=[report_output]
	)

if __name__ == "__main__":
	demo.launch()
