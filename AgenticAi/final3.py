import cv2
import numpy as np
from groq import Groq
import requests
from bs4 import BeautifulSoup
import random
import re
import os
import time
# ----------------------------------------------------
# API KEYS
# ----------------------------------------------------

GROQ_KEY = os.getenv("GROQ_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
client = Groq(api_key=GROQ_KEY)
MODEL = "llama-3.3-70b-versatile"

# ----------------------------------------------------
# GROQ CHAT
# ----------------------------------------------------


def groq_chat(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
    )
    return response.choices[0].message.content


# ----------------------------------------------------
# WEATHER AGENT
# ----------------------------------------------------

def get_weather(city, api_key=None):
    """Fetch current weather for a city using OpenWeatherMap API."""
    key = api_key or WEATHER_API_KEY
    if not key:
        return {"error": "WEATHER_API_KEY not set"}

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": key,
        "units": "metric"
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
    except Exception as e:
        return {"error": f"Network error: {e}"}
    if resp.status_code == 401:
        return {"error": "Invalid API key. New keys take ~10 min to activate."}
    if resp.status_code != 200:
        return {"error": f"Could not fetch weather for '{city}' (HTTP {resp.status_code})"}

    data = resp.json()
    return {
        "city": data.get("name", city),
        "temp": data["main"]["temp"],
        "feels_like": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "description": data["weather"][0]["description"],
        "icon": data["weather"][0]["icon"],
        "wind_speed": data["wind"]["speed"],
    }


def weather_aware_fashion_agent(complexion, style, occasion, weather_info):
    """Generate outfit advice that factors in current weather."""
    weather_str = (
        f"Weather: {weather_info['description']}, "
        f"Temperature: {weather_info['temp']}°C (feels like {weather_info['feels_like']}°C), "
        f"Humidity: {weather_info['humidity']}%, "
        f"Wind: {weather_info['wind_speed']} m/s"
    )
    prompt = f"""
Act as a Korean fashion stylist.

Skin tone: {complexion}
Style: {style}
Occasion: {occasion}
{weather_str}

Give weather-appropriate outfit recommendations:
- Outfit description (consider the temperature and weather conditions)
- Colors suited for the complexion and weather
- Fabric recommendations for the weather
- Layering advice if needed
- Vibe
(No makeup, no accessories)
"""
    return groq_chat(prompt)


# ----------------------------------------------------
# FASHION AGENT
# ----------------------------------------------------
def fashion_agent(complexion, style, occasion):
    prompt = f"""
Act as a Korean fashion stylist.

Skin tone: {complexion}
Style: {style}
Occasion: {occasion}

Give:
- Outfit description
- Colors
- Vibe
(No makeup, no accessories)
"""
    return groq_chat(prompt)


def weather_hairstyle_agent(complexion, face_shape, weather_info):
    """Hair advice that considers weather (humidity, wind, rain)."""
    weather_str = (
        f"Weather: {weather_info['description']}, "
        f"Humidity: {weather_info['humidity']}%, "
        f"Wind: {weather_info['wind_speed']} m/s"
    )
    prompt = f"""
You are a Korean hair stylist.

Skin tone: {complexion}
Face shape: {face_shape}
{weather_str}

Give weather-appropriate hair recommendations:
- Best haircut
- Best bangs
- Best length
- Best hair color
- Tips to manage hair in this weather (humidity/wind/rain)
"""
    return groq_chat(prompt)


# ----------------------------------------------------
# HAIR AGENT
# ----------------------------------------------------
def hairstyle_agent(complexion, face_shape):
    prompt = f"""
You are a Korean hair stylist.

Skin tone: {complexion}
Face shape: {face_shape}

Give:

- Best haircut
- Best bangs
- Best length
- Best hair color
"""
    return groq_chat(prompt)


# ----------------------------------------------------
# SEARCH QUERY EXTRACTOR (AI-powered)
# ----------------------------------------------------
def extract_search_queries(styling_text):
    """Use AI to generate short Amazon search queries from the styling text."""
    try:
        prompt = f"""From this outfit recommendation, give me exactly 2 short Amazon India search queries (max 4 words each).
Line 1: dress search query
Line 2: heels/shoes search query
Only output the 2 lines, nothing else.

Outfit text: {styling_text[:500]}"""
        result = groq_chat(prompt)
        lines = [l.strip() for l in result.strip().split("\n") if l.strip()]
        dress_q = lines[0] if len(lines) > 0 else "women korean dress"
        heel_q = lines[1] if len(lines) > 1 else "women korean heels"
        # Clean up any numbering like "1. " or "- "
        dress_q = re.sub(r'^[\d\.\-\)\s]+', '', dress_q).strip()
        heel_q = re.sub(r'^[\d\.\-\)\s]+', '', heel_q).strip()
        return dress_q[:50], heel_q[:50]
    except Exception:
        return "women korean fashion dress", "women korean fashion heels"


# ----------------------------------------------------
# AMAZON SCRAPER HELPERS
# ----------------------------------------------------
headers_list = [
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
    },
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    },
]


def clean_amazon_link(full_url):
    m = re.search(r"(\/dp\/[A-Z0-9]+)", full_url)
    if m:
        return "https://www.amazon.in" + m.group(1)

    m = re.search(r"(\/gp\/product\/[A-Z0-9]+)", full_url)
    if m:
        return "https://www.amazon.in" + m.group(1)

    return None


def scrape_amazon(query, limit=3):
    q = query.replace(" ", "+")
    url = f"https://www.amazon.in/s?k={q}"

    hdrs = random.choice(headers_list).copy()
    hdrs["Referer"] = "https://www.amazon.in/"

    try:
        response = requests.get(url, headers=hdrs, timeout=10)
    except Exception:
        return []
    if response.status_code != 200:
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    items = soup.find_all("div", {"data-component-type": "s-search-result"})

    results = []

    for it in items:
        try:
            sponsored = it.find("span", string=lambda s: s and "Sponsored" in s)
            if sponsored:
                continue

            title_tag = it.find("span", class_="a-size-medium")
            if not title_tag:
                title_tag = it.find("span", class_="a-size-base-plus")
            if not title_tag:
                continue

            name = title_tag.text.strip()

            link_tag = it.find("a", class_="a-link-normal")
            if not link_tag:
                continue

            raw_link = "https://www.amazon.in" + link_tag["href"]
            clean_link = clean_amazon_link(raw_link)
            if not clean_link:
                continue

            price_tag = it.find("span", class_="a-price-whole")
            price = price_tag.text.replace(",", "") if price_tag else "N/A"

            results.append({
                "site": "Amazon",
                "name": name,
                "price": price,
                "link": clean_link
            })

            if len(results) >= limit:
                break

        except:
            continue

    return results


# ----------------------------------------------------
# GET REAL CLOTHES
# ----------------------------------------------------
def get_real_clothes_and_heels(styling_text):
    dress_query, heel_query = extract_search_queries(styling_text)

    amazon_dress = scrape_amazon(dress_query, 3)

    # Retry with simpler query if no results (with delay to avoid rate limit)
    if not amazon_dress:
        time.sleep(1)
        amazon_dress = scrape_amazon("women korean dress", 3)
    if not amazon_dress:
        time.sleep(1)
        amazon_dress = scrape_amazon("women dress", 3)

    time.sleep(0.5)
    amazon_heel = scrape_amazon(heel_query, 3)

    if not amazon_heel:
        time.sleep(1)
        amazon_heel = scrape_amazon("women heels", 3)

    if not amazon_dress:
        amazon_dress = [{"site": "Amazon", "name": "No results", "price": "N/A", "link": "N/A"}]
    if not amazon_heel:
        amazon_heel = [{"site": "Amazon", "name": "No results", "price": "N/A", "link": "N/A"}]

    return amazon_dress, amazon_heel





# ----------------------------------------------------
# FACE SCAN
# ----------------------------------------------------
def detect_skin_and_face_shape():
    print("\n📸 Opening webcam… Press SPACE to capture.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Webcam not found")
        return None, None

    net = cv2.dnn.readNetFromCaffe(
        "deploy.prototxt",
        "res10_300x300_ssd_iter_140000.caffemodel"
    )

    last_tone = None
    ratio = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                     1.0, (300, 300), (104, 177, 123))

        net.setInput(blob)
        detections = net.forward()

        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf < 0.6:
                continue

            x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            face_w = x2 - x1
            face_h = y2 - y1
            ratio = face_w / face_h

            cheek = frame[
                y1 + int(face_h * 0.55): y1 + int(face_h * 0.70),
                x1 + int(face_w * 0.25): x1 + int(face_w * 0.75)
            ]

            if cheek.size > 0:
                ycrcb = cv2.cvtColor(cheek, cv2.COLOR_BGR2YCrCb)
                Cr = np.mean(ycrcb[:, :, 1])
                Cb = np.mean(ycrcb[:, :, 2])

                score = (Cr - Cb) / (Cr + Cb + 1e-6)

                if score < 0.05:
                    last_tone = "cool"
                elif score < 0.18:
                    last_tone = "neutral"
                else:
                    last_tone = "warm"

        cv2.imshow("Scan Tone + Shape", frame)
        if cv2.waitKey(1) == 32:
            break

    cap.release()
    cv2.destroyAllWindows()

    if ratio < 0.75:
        shape = "long"
    elif ratio < 0.9:
        shape = "oval"
    elif ratio < 1.05:
        shape = "round"
    elif ratio < 1.20:
        shape = "square"
    else:
        shape = "heart"

    print("\nDetected Skin Tone:", last_tone)
    print("Detected Face Shape:", shape)

    return last_tone, shape


# ----------------------------------------------------
# ORCHESTRATOR
# ----------------------------------------------------
class StylistOrchestrator:

    def run(self):
        print("\n✨ K-FASHION AI — FULL SYSTEM ✨")

        print("\n1) Webcam Scan\n2) Manual Input")
        c = input("Choose 1 or 2: ")

        if c == "1":
            complexion, face_shape = detect_skin_and_face_shape()
        else:
            complexion = input("Enter complexion: ")
            face_shape = input("Enter face shape: ")

        style = input("Style (cute/chic/classy/minimal): ")
        occasion = input("Occasion (date/office/party/casual): ")

        city = input("Enter your city for weather: ")
        weather_info = get_weather(city)

        if "error" in weather_info:
            print("⚠️", weather_info["error"])
            styling = fashion_agent(complexion, style, occasion)
            hair = hairstyle_agent(complexion, face_shape)
        else:
            print(f"\n🌤️ Weather in {weather_info['city']}: {weather_info['description']}, {weather_info['temp']}°C")
            styling = weather_aware_fashion_agent(complexion, style, occasion, weather_info)
            hair = weather_hairstyle_agent(complexion, face_shape, weather_info)

        print("\nSTYLE RECOMMENDATION:\n", styling)
        print("\nHAIR RECOMMENDATION:\n", hair)

        dresses, heels = get_real_clothes_and_heels(styling)

        print("\n👗 TOP DRESSES:")
        for d in dresses:
            print(f"{d['site']} | {d['name']} — ₹{d['price']}\n{d['link']}\n")

        print("\n👠 TOP HEELS:")
        for h in heels:
            print(f"{h['site']} | {h['name']} — ₹{h['price']}\n{h['link']}\n")


# ----------------------------------------------------
# RUN
# ----------------------------------------------------
if __name__ == "__main__":
    StylistOrchestrator().run()
