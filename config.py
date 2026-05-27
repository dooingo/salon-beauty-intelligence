"""
config.py — Central settings for the Salon & Beauty Industry Intelligence Platform.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEWS_API_KEY   = os.getenv("NEWS_API_KEY")

# --- OpenAI Model ---
OPENAI_MODEL = "gpt-4o-mini"
MAX_TOKENS   = 2000

# --- News Fetching ---
MAX_ARTICLES      = 30
ARTICLE_MAX_CHARS = 3500

# --- Platform identity (drives default scan mode in fetcher + main.py) ---
PLATFORM_NAME          = "Salon & Beauty"
PLATFORM_INDUSTRY_SLUGS = [
    "salon", "beauty", "salon & beauty", "salon and beauty",
    "hair salon", "beauty industry",
]

# --- Trend Categories ---
TREND_CATEGORIES = [
    "Hair Salons & Barbershops",
    "Nail & Beauty Services",
    "Skincare & Wellness",
    "Salon Technology",
    "Pricing & Labor",
    "Consumer Trends",
    "Business Operations",
    "Regulation & Compliance",
    "Supply Chain & Products",
    "Other",
]

# --- Key companies to track for mention frequency ---
KEY_COMPANIES = [
    # Salon chains
    "Great Clips", "Sport Clips", "Supercuts", "Regis Corporation",
    "Cost Cutters", "Fantastic Sam's", "Hair Cuttery",
    "Drybar", "Blo Blow Dry Bar",
    # Waxing / beauty services
    "European Wax Center", "Waxing the City",
    # Nail
    "Milk + Honey", "Heyday",
    # Retail / pro supply
    "Ulta Beauty", "Sally Beauty", "CosmoProf",
    # Professional product brands
    "L'Oréal Professional", "Wella", "Schwarzkopf",
    "Redken", "Joico", "OPI", "Essie", "CND",
    # Booking & salon tech
    "Booksy", "Vagaro", "Mindbody", "Fresha",
    "GlossGenius", "Square", "Boulevard",
    # Marketplaces
    "StyleSeat", "Treatwell",
]

# --- Multi-query news search ---
SEARCH_QUERIES = [
    "hair salon business trends 2025 2026",
    "salon industry pricing labor costs",
    "beauty salon consumer spending trends",
    "nail salon industry growth demand",
    "barbershop business trends revenue",
    "salon booking software technology",
    "salon owner business challenges",
    "beauty industry supply chain products",
    "skincare wellness spa trends",
    "salon franchise growth competition",
]

# --- Curated salon/beauty RSS feeds ---
RSS_FEEDS = [
    "https://www.modernsalon.com/rss/all",
    "https://www.salontoday.com/rss/all",
    "https://www.nailpro.com/rss/all",
    "https://www.beautylaunchpad.com/feed/",
    "https://www.americansalon.com/rss/all",
]

# --- Output directories ---
DATA_DIR    = "data"
HISTORY_DIR = "history"
