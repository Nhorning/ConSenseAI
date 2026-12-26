import signal
import requests
import http.client
import urllib3.exceptions

TWITTERAPIIO_TIMEOUT = 15  # seconds; without one a stalled request could freeze the bot
TWITTERAPIIO_GONE_FILE = 'twitterapiio_gone_ids.json'  # tweets twitterapi.io reported as deleted (HTTP 410)
TWITTERAPIIO_GONE_MAX = 5000
_twitterapiio_gone = None
# twitterapi.io shut down for good on Dec 19, 2026 and answers every request with HTTP 410.
# Full text of long posts now comes from X's own API (note_tweet, see FullTextClient).
TWITTERAPIIO_DISCONTINUED = True


def _twitterapiio_gone_ids():
    global _twitterapiio_gone
    if _twitterapiio_gone is None:
        try:
            import json
            with open(TWITTERAPIIO_GONE_FILE, 'r') as f:
                _twitterapiio_gone = [str(i) for i in json.load(f)]
        except Exception:
            _twitterapiio_gone = []
    return _twitterapiio_gone


def _mark_twitterapiio_gone(tweet_id):
    import json, os
    gone = _twitterapiio_gone_ids()
    if str(tweet_id) in gone:
        return
    gone.append(str(tweet_id))
    del gone[:-TWITTERAPIIO_GONE_MAX]
    try:
        tmp = TWITTERAPIIO_GONE_FILE + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(gone, f)
        os.replace(tmp, TWITTERAPIIO_GONE_FILE)
    except Exception as e:
        print(f"[twitterapi.io] Could not save deleted-tweet list: {e}")


def _fetch_twitterapiio_tweet(tweet_id, api_key):
    """GET one tweet from twitterapi.io. Returns the parsed JSON, or None if the tweet is
    deleted. Deleted tweets (HTTP 410) are remembered and never requested again: the same
    150 deleted tweets were being re-requested up to 28 times each. Raises
    requests.RequestException on other errors."""
    if TWITTERAPIIO_DISCONTINUED:
        return None
    if str(tweet_id) in _twitterapiio_gone_ids():
        print(f"[twitterapi.io] Skipping tweet {tweet_id}: already known to be deleted")
        return None
    response = requests.get("https://api.twitterapi.io/twitter/tweets",
                            headers={"X-API-Key": f"{api_key}"},
                            params={"tweet_ids": f"{tweet_id}"},
                            timeout=TWITTERAPIIO_TIMEOUT)
    if response.status_code == 410:
        print(f"[twitterapi.io] Tweet {tweet_id} is deleted (HTTP 410); remembering it")
        _mark_twitterapiio_gone(tweet_id)
        return None
    response.raise_for_status()
    return response.json()

# Fetch the full text of a tweet using twitterapi.io
def get_full_text_twitterapiio(tweet_id, api_key):
    """
    Fetch the full text of a tweet using twitterapi.io API.
    Args:
        tweet_id (str or int): The tweet ID to fetch.
        api_key (str, optional): The API key for twitterapi.io. If None, loads from keys.txt.
    Returns:
        str: The full text of the tweet, or empty string on error.
    """
    if api_key is None:
        print(f'attempting to fetch tweet {tweet_id} from twitterapi.io with key [None]')
    else:
        print(f'attempting to fetch tweet {tweet_id} from twitterapi.io with key {api_key[:10]}')
    try:
        data = _fetch_twitterapiio_tweet(tweet_id, api_key)
        if data is None:
            return ""
        # twitterapi.io returns tweets under 'tweets' as a list of dicts
        tweets = data.get("tweets", [])
        if tweets and isinstance(tweets, list):
            tweet_obj = tweets[0] if len(tweets) > 0 else None
            if tweet_obj and "text" in tweet_obj:
                return tweet_obj["text"]
        print(f"[twitterapi.io] No tweet text found for id {tweet_id}. Response: {data}")
        return ""
    except requests.RequestException as e:
        print(f"Error fetching tweet {tweet_id} from twitterapi.io: {e}")
        return ""

def get_tweet_data_twitterapiio(tweet_id, api_key):
    """
    Fetch full tweet data from twitterapi.io as a fallback when rate limited.
    Returns a dict that mimics Tweepy's tweet structure for ancestor chain building.
    """
    print(f'[twitterapi.io Fallback] Fetching tweet {tweet_id} from twitterapi.io')
    try:
        data = _fetch_twitterapiio_tweet(tweet_id, api_key)
        if data is None:
            return None
        tweets = data.get("tweets", [])
        if tweets and isinstance(tweets, list) and len(tweets) > 0:
            tweet_data = tweets[0]
            
            # Convert referenced_tweets to objects with .type and .id attributes
            # Twitter API format: [{"type": "replied_to", "id": "123"}, ...]
            referenced_tweets = []
            for ref in tweet_data.get('referenced_tweets', []):
                if isinstance(ref, dict):
                    class RefObj:
                        def __init__(self, ref_dict):
                            self.type = ref_dict.get('type')
                            self.id = ref_dict.get('id')
                    referenced_tweets.append(RefObj(ref))
            
            # Create a simple dict that has the fields we need for ancestor chain building
            return {
                'id': tweet_data.get('id'),
                'text': tweet_data.get('text', ''),
                'author_id': tweet_data.get('author_id'),
                'created_at': tweet_data.get('created_at'),
                'conversation_id': tweet_data.get('conversation_id'),
                'in_reply_to_user_id': tweet_data.get('in_reply_to_user_id'),
                'referenced_tweets': referenced_tweets,
                'entities': tweet_data.get('entities'),
                'attachments': tweet_data.get('attachments')
            }
        print(f"[twitterapi.io Fallback] No tweet data found for id {tweet_id}")
        return None
    except requests.RequestException as e:
        print(f"[twitterapi.io Fallback] Error fetching tweet {tweet_id}: {e}")
        return None

import json
import os
import time
import datetime
import sys
import re
import webbrowser as web_open
import ast
import socket


def parse_bot_reply_entry(br):
    """
    Parse a bot_reply entry from cache, handling corrupted stringified dicts.
    Returns a dict if successful, None if parsing fails.
    
    Args:
        br: Entry from bot_replies list (can be dict, stringified dict, or tweet ID string)
    
    Returns:
        dict if parseable, None otherwise
    """
    if isinstance(br, dict):
        return br
    elif isinstance(br, str):
        # Try to parse if it's a stringified dict
        if br.startswith('{') or br.startswith("{'"):
            try:
                return ast.literal_eval(br)
            except:
                return None
        else:
            # Simple tweet ID string - can't extract metadata
            return None
    else:
        # Unknown type
        return None


def _search_last_filename(search_term: str):
    safe = re.sub(r'[^a-zA-Z0-9_-]', '_', search_term)[:64]
    return SEARCH_LAST_FILE_PREFIX + safe + '.txt'


# Core constants (restored)
KEY_FILE = 'keys.txt'
LOG_MAX_SIZE_MB = 10  # Rotate log if larger than this (MB)
LOG_MAX_ROTATIONS = 5  # Keep this many rotated log files
MAX_BOT_TWEETS = 1000  # Max entries in bot_tweets.json
MAX_ANCESTOR_CHAINS = 500  # Max conversations in ancestor_chains.json
TWEETS_FILE = 'bot_tweets.json'  # File to store bot's tweets
ANCESTOR_CHAIN_FILE = 'ancestor_chains.json'


class LoggerWriter:
    def __init__(self, filename):
        self.filename = filename
        try:
            self.file = open(filename, 'a')
        except Exception:
            self.file = None

    def _rotate_log(self):
        # Use our own handle's position: after a rotation the old code kept writing to the
        # renamed file (output.log.1), which then grew without limit (one reached 84 MB).
        try:
            if self.file is None or self.file.tell() <= LOG_MAX_SIZE_MB * 1024 * 1024:
                return
        except Exception:
            return
        try:
            self.file.close()
        except Exception:
            pass
        try:
            for i in range(LOG_MAX_ROTATIONS - 1, 0, -1):
                old_name = f"{self.filename}.{i}"
                new_name = f"{self.filename}.{i+1}"
                if os.path.exists(old_name):
                    os.rename(old_name, new_name)
            if os.path.exists(self.filename):
                os.rename(self.filename, f"{self.filename}.1")
        except Exception:
            pass
        try:
            self.file = open(self.filename, 'a')
        except Exception:
            self.file = None

    def write(self, text):
        try:
            self._rotate_log()
            if self.file:
                self.file.write(text)
            sys.__stdout__.write(text)
        except Exception:
            pass

    def flush(self):
        try:
            if self.file:
                self.file.flush()
            sys.__stdout__.flush()
        except Exception:
            pass


# Redirect stdout/stderr to log file if possible
# One shared writer: with separate stdout/stderr writers, a rotation by one left the
# other still writing to the renamed file.
_log_writer = LoggerWriter('output.log')
sys.stdout = _log_writer
sys.stderr = _log_writer

def read_last_search_id(search_term: str):
    """Read the last processed tweet ID for a search term from JSON storage.
    Falls back to old text file format for backward compatibility."""
    # First try new JSON format
    data = _load_json_file(_get_auto_search_file(), {})
    last_ids = data.get('last_search_ids', {})
    if search_term in last_ids:
        return int(last_ids[search_term])
    
    # Fall back to old text file format for backward compatibility
    fn = _search_last_filename(search_term)
    if os.path.exists(fn):
        try:
            with open(fn, 'r') as f:
                v = f.read().strip()
                if v:
                    tweet_id = int(v)
                    # Migrate to new format
                    write_last_search_id(search_term, tweet_id)
                    return tweet_id
        except Exception:
            pass
    return None

def write_last_search_id(search_term: str, tweet_id):
    """Write the last processed tweet ID for a search term to JSON storage.
    If tweet_id is None, removes the entry to reset the search."""
    data = _load_json_file(_get_auto_search_file(), {})
    if 'last_search_ids' not in data:
        data['last_search_ids'] = {}
    if tweet_id is None:
        # Remove the entry to reset
        if search_term in data['last_search_ids']:
            del data['last_search_ids'][search_term]
            print(f"[Search ID] Removed stale since_id for '{search_term}'")
    else:
        data['last_search_ids'][search_term] = str(tweet_id)
    _save_json_file(_get_auto_search_file(), data)

import contextlib
import tempfile

@contextlib.contextmanager
def _atomic_open(path):
    """Drop-in replacement for open(path, 'w') that never leaves a half-written file.

    Writes go to a temp file in the same directory, which is fsynced and then
    atomically swapped in with os.replace() only if the block exits cleanly.
    If the block raises (including timeouts via SIGALRM or KeyboardInterrupt),
    the temp file is deleted and the original file is left untouched.
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=os.path.basename(path) + '.', suffix='.tmp')
    try:
        # Preserve the existing file's permissions (mkstemp creates files as 0600)
        try:
            os.chmod(tmp_path, os.stat(path).st_mode & 0o777)
        except FileNotFoundError:
            os.chmod(tmp_path, 0o664)
        with os.fdopen(fd, 'w') as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

def _load_json_file(path, default):
    try:
        if os.path.exists(path):
            with open(path, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Error loading {path}: {e}")
    return default

def _save_json_file(path, data):
    try:
        with _atomic_open(path) as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"Error saving {path}: {e}")

def _increment_daily_count():
    data = _load_json_file(SEARCH_REPLY_COUNT_FILE, {})
    today = datetime.date.today().isoformat()
    data.setdefault(today, 0)
    data[today] += 1
    _save_json_file(SEARCH_REPLY_COUNT_FILE, data)


def _get_today_count():
    data = _load_json_file(SEARCH_REPLY_COUNT_FILE, {})
    today = datetime.date.today().isoformat()
    return int(data.get(today, 0))

# Auto search terms persistence
def _get_auto_search_file():
    """Get filename for storing auto-generated search terms and last search IDs."""
    return f'auto_search_terms_{username}.json'

def load_auto_search_state():
    """Load current search term, history of used terms, and last search IDs.
    
    Returns:
        tuple: (current_term, used_terms_list, last_search_ids_dict)
    """
    data = _load_json_file(_get_auto_search_file(), {})
    current = data.get('current_term', None)
    used = data.get('used_terms', [])
    last_ids = data.get('last_search_ids', {})
    if current and used:
        print(f"[Auto Search] Loaded persistent state: current='{current}', {len(used)} used terms, {len(last_ids)} search IDs")
    return current, used, last_ids

def save_auto_search_state(current_term, used_terms, last_search_ids=None):
    """Save current search term, history, and last search IDs.
    
    Args:
        current_term: The currently active search term
        used_terms: List of all search terms used (including current)
        last_search_ids: Dict mapping search terms to their last processed tweet IDs (optional)
    """
    # Load existing data to preserve last_search_ids if not provided
    existing_data = _load_json_file(_get_auto_search_file(), {})
    
    data = {
        'current_term': current_term,
        'used_terms': used_terms,
        'last_search_ids': last_search_ids if last_search_ids is not None else existing_data.get('last_search_ids', {}),
        'last_updated': datetime.datetime.now().isoformat()
    }
    _save_json_file(_get_auto_search_file(), data)
    print(f"[Auto Search] Saved state: current='{current_term}', {len(used_terms)} total used terms")

# Compute current search cap based on interval
def get_current_search_cap(max_daily_cap, interval_hours, cap_increase_time='10:00'):
    now = datetime.datetime.now()
    try:
        cap_hour, cap_minute = map(int, cap_increase_time.split(':'))
    except Exception:
        cap_hour, cap_minute = 10, 0
    start_minutes = cap_hour * 60 + cap_minute
    now_minutes = now.hour * 60 + now.minute
    if now_minutes < start_minutes:
        increments = 0
    else:
        increments = int(((now_minutes - start_minutes) / 60) // interval_hours)
    cap = min(1 + increments, max_daily_cap)
    return cap

def _get_cn_score_history_file(username):
    '''Deprecated - scores now stored in cn_written_{username}.json'''
    return f"cn_score_history_{username}.json"

def load_score_history(username):
    """Load ClaimOpinion scores from cn_written file (most recent 50 with scores)"""
    written_file = f'cn_written_{username}.json'
    if os.path.exists(written_file):
        try:
            with open(written_file, 'r') as f:
                written_notes = json.load(f)
            
            # Extract scores with timestamps, filter out None values
            scores_with_time = []
            for post_id, data in written_notes.items():
                if data.get('score') is not None:
                    scores_with_time.append({
                        'score': data['score'],
                        'timestamp': data.get('timestamp', '')
                    })
            
            # Sort by timestamp (most recent last) and take last 50
            scores_with_time.sort(key=lambda x: x['timestamp'])
            recent_scores = scores_with_time[-50:]
            
            return [item['score'] for item in recent_scores]
        except Exception as e:
            print(f"[Score History] Error loading {written_file}: {e}")
            return []
    return []

def save_score_history(username, scores):
    """Deprecated - scores are now saved in cn_written_{username}.json"""
    # This function is no longer used - scores are saved with each note in cn_written file
    pass

def add_score_to_history(username, score):
    """Deprecated - scores are now saved in cn_written_{username}.json"""
    # This function is no longer used - scores are saved with each note in cn_written file
    pass

def get_score_distribution(username):
    """
    Calculate distribution of last 50 scores.
    Returns dict with 'high_pct', 'medium_pct', 'low_pct' based on predicted buckets.
    
    Thresholds determined empirically from Twitter API verification reports:
    - High: score >= 0.145 (midpoint between max Medium=-0.037 and min High=0.327)
    - Medium: score >= -2.109 (midpoint between max Low=-2.468 and min Medium=-1.750)
    - Low: score < -2.109
    
    Based on 36 verified notes: 16 High, 13 Medium, 7 Low (updated Jan 11, 2026 23:27).
    """
    scores = load_score_history(username)
    if not scores:
        return {'high_pct': 100.0, 'medium_pct': 0.0, 'low_pct': 0.0, 'count': 0}
    
    high_count = 0
    medium_count = 0
    low_count = 0
    
    for score in scores:
        if score >= 0.145:
            high_count += 1
        elif score >= -2.109:
            medium_count += 1
        else:
            low_count += 1
    
    total = len(scores)
    return {
        'high_pct': (high_count / total) * 100,
        'medium_pct': (medium_count / total) * 100,
        'low_pct': (low_count / total) * 100,
        'count': total
    }

# ClaimOpinion score buckets, empirically matched to Twitter's verification reports
CN_HIGH_SCORE_THRESHOLD = 0.145
CN_LOW_SCORE_THRESHOLD = -2.109


def should_reject_score(username, score):
    """
    Determine if a score should be rejected based on rolling distribution.
    
    Rules:
    - At least 30% must score High on ClaimOpinion
    - No more than 30% can score Low on ClaimOpinion
    
    Strategy:
    - If Low scores at or above 30%, reject Low scores
    - If High scores below 30%, reject both Medium and Low scores
    - Otherwise accept Medium and High scores
    
    Thresholds match Twitter API's actual bucket assignments (from verification reports).
    """
    dist = get_score_distribution(username)
    
    # Predict what bucket this score would be (empirically determined from Twitter verification)
    if score >= CN_HIGH_SCORE_THRESHOLD:
        predicted_bucket = "High"
    elif score >= CN_LOW_SCORE_THRESHOLD:
        predicted_bucket = "Medium"
    else:
        predicted_bucket = "Low"
    
    # Check if High percentage is below 32% - if so, we need more High scores (32% provides margin above 30% requirement)
    if dist['high_pct'] < 32:
        if predicted_bucket != "High":
            return True, f"Score: {score:.3f} → {predicted_bucket} (REJECTED: need more High scores, currently {dist['high_pct']:.1f}%)"
        else:
            return False, f"Score: {score:.3f} → {predicted_bucket} (ACCEPTED: boosting High %, currently {dist['high_pct']:.1f}%)"
    
    # Check if Low percentage is at or above 30% - reject Low scores
    if dist['low_pct'] >= 30:
        if predicted_bucket == "Low":
            return True, f"Score: {score:.3f} → {predicted_bucket} (REJECTED: Low at {dist['low_pct']:.1f}%, at/above 30% limit)"
        else:
            return False, f"Score: {score:.3f} → {predicted_bucket} (ACCEPTED: Low % under control at {dist['low_pct']:.1f}%)"
    
    # Otherwise accept the score
    return False, f"Score: {score:.3f} → {predicted_bucket} (ACCEPTED: within acceptable ranges, High={dist['high_pct']:.1f}%, Low={dist['low_pct']:.1f}%)"
    

def get_score_examples(username, num_high=3, num_low=3, offset=0):
    """
    Get examples of notes rated helpful vs not helpful by Twitter.
    Returns dict with 'helpful_examples' and 'not_helpful_examples' lists.
    
    Args:
        username: Username for the cn_written file
        num_high: Number of helpful examples to return
        num_low: Number of not-helpful examples to return
        offset: Number of examples to skip (for getting different examples on retries)
    """
    written_file = f'cn_written_{username}.json'
    if not os.path.exists(written_file):
        return {'helpful_examples': [], 'not_helpful_examples': []}
    
    try:
        with open(written_file, 'r') as f:
            written_notes = json.load(f)
        
        # Extract notes with Twitter rating status (without fetching post_text yet)
        helpful_notes = []
        not_helpful_notes = []
        
        for post_id, data in written_notes.items():
            if data.get('note') is None:
                continue
            
            rating_status = data.get('twitter_rating_status', '')
            
            # Check for helpful ratings (includes variations like "currently_rated_helpful")
            if 'helpful' in rating_status and 'not_helpful' not in rating_status:
                helpful_notes.append({
                    'note': data['note'],
                    'post_id': post_id,
                    'post_text': data.get('post_text'),  # May be None
                    'status': rating_status,
                    'timestamp': data.get('timestamp', '')
                })
            # Check for not helpful ratings
            elif 'not_helpful' in rating_status:
                not_helpful_notes.append({
                    'note': data['note'],
                    'post_id': post_id,
                    'post_text': data.get('post_text'),  # May be None
                    'status': rating_status,
                    'timestamp': data.get('timestamp', '')
                })
        
        # Apply offset and limit FIRST to get only the examples we'll display
        helpful_start = offset
        helpful_end = offset + num_high
        helpful_examples = helpful_notes[helpful_start:helpful_end]
        
        not_helpful_start = offset
        not_helpful_end = offset + num_low
        not_helpful_examples = not_helpful_notes[not_helpful_start:not_helpful_end]
        
        # NOW fetch missing post_text ONLY for the selected examples
        needs_save = False
        for example in helpful_examples + not_helpful_examples:
            if not example.get('post_text') and example.get('post_id'):
                try:
                    api_key = keys.get('TWITTERAPIIO_KEY')
                    if api_key:
                        print(f"[Score Examples] Fetching missing post text for {example['post_id']}")
                        fetched_text = get_full_text_twitterapiio(example['post_id'], api_key)
                        if fetched_text:
                            example['post_text'] = fetched_text
                            # Update the stored data
                            written_notes[example['post_id']]['post_text'] = fetched_text
                            needs_save = True
                            print(f"[Score Examples] Successfully fetched post text for {example['post_id']}")
                except Exception as fetch_error:
                    print(f"[Score Examples] Error fetching post text for {example['post_id']}: {fetch_error}")
        
        # Save updates if we fetched any missing post texts
        if needs_save:
            try:
                with _atomic_open(written_file) as f:
                    json.dump(written_notes, f, indent=2)
                print(f"[Score Examples] Updated {written_file} with fetched post texts")
            except Exception as save_error:
                print(f"[Score Examples] Error saving updates: {save_error}")
        
        return {
            'helpful_examples': helpful_examples,
            'not_helpful_examples': not_helpful_examples
        }
    except Exception as e:
        print(f"[Score Examples] Error loading examples: {e}")
        return {'helpful_examples': [], 'not_helpful_examples': []}

def get_score_based_examples(username, num_high=3, num_low=3, offset=0):
    """
    Get examples of highest and lowest scoring notes for verification pass prompts.
    Returns dict with 'high_examples' and 'low_examples' lists.
    
    Args:
        username: Username for the cn_written file
        num_high: Number of high-scoring examples to return
        num_low: Number of low-scoring examples to return
        offset: Number of examples to skip (for getting different examples on retries)
    """
    written_file = f'cn_written_{username}.json'
    if not os.path.exists(written_file):
        return {'high_examples': [], 'low_examples': []}
    
    try:
        with open(written_file, 'r') as f:
            written_notes = json.load(f)
        
        # Extract notes with scores (skip None notes and None scores)
        notes_with_scores = []
        for post_id, data in written_notes.items():
            if data.get('note') is not None and data.get('score') is not None:
                notes_with_scores.append({
                    'note': data['note'],
                    'score': data['score'],
                    'timestamp': data.get('timestamp', '')
                })
        
        if not notes_with_scores:
            return {'high_examples': [], 'low_examples': []}
        
        # Sort by score (highest first)
        notes_with_scores.sort(key=lambda x: x['score'], reverse=True)
        
        # Get top N highest and bottom N lowest with offset
        # For high scores: skip offset examples, then take num_high
        high_start = offset
        high_end = offset + num_high
        high_examples = notes_with_scores[high_start:high_end]
        
        # For low scores: skip offset from the end, then take num_low
        low_start = max(0, len(notes_with_scores) - num_low - offset)
        low_end = len(notes_with_scores) - offset if offset > 0 else len(notes_with_scores)
        low_examples = notes_with_scores[low_start:low_end]
        
        return {
            'high_examples': high_examples,
            'low_examples': low_examples
        }
    except Exception as e:
        print(f"[Score Examples] Error loading score-based examples: {e}")
        return {'high_examples': [], 'low_examples': []}

    # Check if Low percentage is approaching 30% - if so, reject Low scores
    if dist['low_pct'] >= 25:  # Start rejecting at 25% to stay under 30%
        if predicted_bucket == "Low":
            return True, f"Score: {score:.3f} → {predicted_bucket} (REJECTED: Low at {dist['low_pct']:.1f}%, approaching 30% limit)"
        else:
            return False, f"Score: {score:.3f} → {predicted_bucket} (ACCEPTED: Low at {dist['low_pct']:.1f}%)"
    
    # Otherwise, accept all scores
    return False, f"Score: {score:.3f} → {predicted_bucket} (ACCEPTED: within acceptable range, High={dist['high_pct']:.1f}%, Low={dist['low_pct']:.1f}%)"

def _add_sent_hash(reply_text: str):
    # store hash keyed by timestamp
    data = _load_json_file(SENT_HASHES_FILE, {})
    h = str(abs(hash(reply_text)))
    data[h] = int(time.time())
    # prune old entries beyond dedupe window
    window = int(float(args.dedupe_window_hours) * 3600)
    cutoff = int(time.time()) - window
    for k, v in list(data.items()):
        if v < cutoff:
            del data[k]
    _save_json_file(SENT_HASHES_FILE, data)

def _is_duplicate(reply_text: str):
    data = _load_json_file(SENT_HASHES_FILE, {})
    h = str(abs(hash(reply_text)))
    return h in data

def _has_replied_to_conversation_via_search(conversation_id: str, bot_user_id):
    """
    Check if bot has already replied to this conversation by examining ancestor_chains.json.
    Returns True if the bot has any replies in this conversation thread.
    """
    chains = load_ancestor_chains()
    conv_id_str = str(conversation_id)
    
    if conv_id_str not in chains:
        # No cached data for this conversation
        return False
    
    cache_entry = chains[conv_id_str]
    
    # Check if there are any bot replies recorded
    bot_replies = cache_entry.get('bot_replies', []) if isinstance(cache_entry, dict) else []
    if bot_replies:
        print(f"[Search Dedupe] Conversation {conv_id_str[:12]}.. already has {len(bot_replies)} bot replies")
        return True
    
    # Also check the chain itself for bot tweets
    chain = cache_entry.get('chain', cache_entry) if isinstance(cache_entry, dict) else cache_entry
    bot_tweets = load_bot_tweets()
    
    for entry in chain:
        if not isinstance(entry, dict):
            continue
        tweet = entry.get('tweet', {})
        if not isinstance(tweet, dict):
            continue
        
        tweet_id = str(tweet.get('id', ''))
        author_id = str(tweet.get('author_id', ''))
        
        # Check if this is a bot tweet
        if author_id == str(bot_user_id) or tweet_id in bot_tweets:
            print(f"[Search Dedupe] Conversation {conv_id_str[:12]}.. contains bot tweet {tweet_id}")
            return True
    
    return False

def queue_for_approval(item: dict):
    queue = _load_json_file(APPROVAL_QUEUE_FILE, [])
    queue.append(item)
    _save_json_file(APPROVAL_QUEUE_FILE, queue)

def has_bot_replied_to_specific_tweet_id(target_tweet_id):
    """Check if bot has already replied directly to this specific tweet ID.
    
    This is more strict than conversation-level checks - it verifies the bot 
    hasn't already replied to THIS EXACT TWEET before.
    """
    if not target_tweet_id:
        return False
    
    target_id_str = str(target_tweet_id)
    bot_id_str = str(BOT_USER_ID)
    
    # Load ancestor chains to check for bot replies to this specific tweet
    chains = load_ancestor_chains()
    bot_tweets = load_bot_tweets()
    
    for conv_id, cache_entry in chains.items():
        if not isinstance(cache_entry, dict):
            continue
        
        # Check the ancestor chain for bot tweets that are direct replies to our target
        chain = cache_entry.get('chain', [])
        for entry in chain:
            if not isinstance(entry, dict):
                continue
            tweet = entry.get('tweet', {})
            
            # Handle both dict and string representations
            if isinstance(tweet, str):
                # Try to parse string representation
                try:
                    import ast
                    tweet = ast.literal_eval(tweet)
                except:
                    continue
            
            if not isinstance(tweet, dict):
                continue
            
            tweet_id = str(tweet.get('id', ''))
            author_id = str(tweet.get('author_id', ''))
            
            # Is this a bot tweet?
            if author_id == bot_id_str or tweet_id in bot_tweets:
                # Check if it's replying to our target tweet
                # Look for in_reply_to_status_id or check referenced_tweets
                in_reply_to = tweet.get('in_reply_to_status_id')
                if in_reply_to and str(in_reply_to) == target_id_str:
                    print(f"[Tweet-Level Dedupe] Bot already replied to tweet {target_id_str} with reply {tweet_id}")
                    return True
                
                # Also check referenced_tweets for reply relationship
                ref_tweets = tweet.get('referenced_tweets', [])
                if ref_tweets:
                    for ref in ref_tweets:
                        if isinstance(ref, dict) and ref.get('type') == 'replied_to':
                            if str(ref.get('id', '')) == target_id_str:
                                print(f"[Tweet-Level Dedupe] Bot already replied to tweet {target_id_str} with reply {tweet_id}")
                                return True
        
        # Also check bot_replies list
        bot_replies = cache_entry.get('bot_replies', [])
        for br in bot_replies:
            # Parse bot_reply entry (handles corrupted stringified dicts)
            br = parse_bot_reply_entry(br)
            if not br:
                continue
            
            if not isinstance(br, dict):
                continue
            
            # Check in_reply_to_status_id
            in_reply_to = br.get('in_reply_to_status_id')
            if in_reply_to and str(in_reply_to) == target_id_str:
                br_id = str(br.get('id', 'unknown'))
                print(f"[Tweet-Level Dedupe] Bot already replied to tweet {target_id_str} (found in bot_replies: {br_id})")
                return True
            
            # Also check referenced_tweets in bot_replies
            ref_tweets = br.get('referenced_tweets', [])
            if ref_tweets:
                for ref in ref_tweets:
                    if isinstance(ref, dict) and ref.get('type') == 'replied_to':
                        if str(ref.get('id', '')) == target_id_str:
                            br_id = str(br.get('id', 'unknown'))
                            print(f"[Tweet-Level Dedupe] Bot already replied to tweet {target_id_str} (found in bot_replies: {br_id})")
                            return True
    
    return False

def has_bot_replied_to_tweet(tweet_id):
    """Check if bot has already replied to a specific tweet by checking bot_tweets.json for reply target tracking."""
    if not tweet_id:
        return False
    
    tweet_id_str = str(tweet_id)
    
    # Load bot_tweets which are keyed by the bot's tweet ID
    bot_tweets = load_bot_tweets()
    
    # We need to check ancestor chains to find replies where in_reply_to matches our target
    chains = load_ancestor_chains()
    
    for conv_id, cache_entry in chains.items():
        if not isinstance(cache_entry, dict):
            continue
            
        # Check the ancestor chain for bot tweets
        chain = cache_entry.get('chain', [])
        for entry in chain:
            if not isinstance(entry, dict):
                continue
            tweet = entry.get('tweet', {})
            if not isinstance(tweet, dict):
                continue
                
            # Check if this is a bot tweet
            tweet_author = str(tweet.get('author_id', ''))
            tweet_id_from_entry = str(tweet.get('id', ''))
            
            # If this is a bot tweet (either by author or by being in bot_tweets)
            if tweet_author == str(BOT_USER_ID) or tweet_id_from_entry in bot_tweets:
                # Check in_reply_to_user_id to see if it's replying to our target conversation
                # Actually, we need to check if the tweet this bot tweet is replying to
                # is part of the target tweet's thread
                
                # Get the parent tweet ID from the referenced_tweets field if it exists
                # But since referenced_tweets isn't saved, let's use a different approach:
                # Check if this conversation contains our target tweet as the root
                if conv_id == tweet_id_str:
                    # The bot has replied in the conversation started by our target tweet
                    print(f"[Retweet Check] Bot already replied in conversation {tweet_id_str} (tweet {tweet_id_from_entry})")
                    return True
        
        # Also check bot_replies list
        bot_replies = cache_entry.get('bot_replies', [])
        for br in bot_replies:
            # Parse bot_reply entry (handles corrupted stringified dicts)
            br = parse_bot_reply_entry(br)
            if not br or not isinstance(br, dict):
                continue
            
            # If this bot reply is in a conversation rooted at our target tweet
            if conv_id == tweet_id_str:
                print(f"[Retweet Check] Bot already replied in conversation {tweet_id_str} (found in bot_replies)")
                return True
    
    return False


# Removed generate_reply_text_for_tweet to avoid duplicate model orchestration.
# fetch_and_process_search now calls fact_check(..., generate_only=True) to obtain generated reply text.

def fetch_and_process_search(search_term: str, user_id=None):
    """Search and run pipeline with safeguards: daily cap, dedupe, optional human approval."""
    global backoff_multiplier
    last_id = read_last_search_id(search_term)
    # Respect dynamic cap
    today_count = _get_today_count()
    start_time = args.cap_increase_time
    current_cap = get_current_search_cap(
        int(args.search_daily_cap),
        int(args.search_cap_interval_hours),
        start_time
    )
    print(f"[Search] Current dynamic search reply cap: {current_cap} (max: {args.search_daily_cap}, interval: {args.search_cap_interval_hours}h, Start Time: {start_time})")
    if today_count >= current_cap:
        print(f"[Search] Current cap reached ({today_count}/{current_cap}), skipping processing")
        return
    
    # Track users we've already replied to in this search cycle (limit 1 reply per user per cycle)
    replied_users_this_cycle = set()
    
    print(f"[Search] Query='{search_term}' since_id={last_id}")
    try:
        resp = read_client.search_recent_tweets(
            query=search_term,
            since_id=last_id,
            max_results=min(args.search_max_results, 100),
            tweet_fields=["id", "text", "conversation_id", "in_reply_to_user_id", "author_id", "referenced_tweets", "attachments", "entities"],
            expansions=["referenced_tweets.id", "attachments.media_keys", "author_id"],
            media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"],
            user_fields=["username"]
        )
    except tweepy.TweepyException as e:
        error_str = str(e)
        # Check if since_id is too old (outside 7-day window)
        if "since_id" in error_str and "must be a tweet id created after" in error_str:
            print(f"[Search] since_id {last_id} is too old (outside 7-day window), resetting to None")
            # Reset the since_id for this search term so it starts fresh
            write_last_search_id(search_term, None)
            # Retry without since_id
            try:
                resp = read_client.search_recent_tweets(
                    query=search_term,
                    max_results=min(args.search_max_results, 100),
                    tweet_fields=["id", "text", "conversation_id", "in_reply_to_user_id", "author_id", "referenced_tweets", "attachments", "entities"],
                    expansions=["referenced_tweets.id", "attachments.media_keys", "author_id"],
                    media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"],
                    user_fields=["username"]
                )
            except tweepy.TweepyException as retry_e:
                print(f"[Search] API error on retry: {retry_e}")
                backoff_multiplier += 1
                return
        else:
            print(f"[Search] API error: {e}")
            backoff_multiplier += 1
            return

    if not resp or not getattr(resp, 'data', None):
        print(f"[Search] No results for '{search_term}'")
        return

    

    bot_id = BOT_USER_ID

    # Process older -> newer
    for t in resp.data[::-1]:
        # In-loop cap check to prevent overruns
        today_count = _get_today_count()
        if today_count >= current_cap:
            print(f"[Search] Cap reached during processing ({today_count}/{current_cap}), stopping batch early.")
            break
        # Build full context including ancestor chain and thread, only once
        # Pass explicit bot username (global username expected to be set from args)
        context = get_tweet_context(t, resp.includes if hasattr(resp, 'includes') else None, bot_username=username if 'username' in globals() else None)
        context['mention'] = t
        context['context_instructions'] = "\nPrompt: appropriately respond to this tweet."
        
        # basic guard: don't reply to ourselves
        tweet_author = str(getattr(t, 'author_id', ''))
        if bot_id and tweet_author == str(bot_id):
            print(f"[Search] Skipping self tweet {t.id}")
            continue
        
        # Skip retweets - we only reply to original content
        if context.get('is_retweet'):
            print(f"[Search] Skipping retweet {t.id}")
            continue
        
        # CRITICAL: Check if we've already replied to this EXACT tweet ID before
        if has_bot_replied_to_specific_tweet_id(t.id):
            print(f"[Search] Skipping {t.id}: bot already replied to this specific tweet")
            continue
        
        # Check if we've already replied to this user in this search cycle
        if tweet_author in replied_users_this_cycle:
            print(f"[Search Cycle Limit] SKIPPING: Already replied to user {tweet_author} in this search cycle")
            continue
        
        # For retweets, also check if we've already replied to ANY retweet of the same original tweet in this cycle
        original_conv_id = context.get('original_conversation_id')
        if original_conv_id and original_conv_id in replied_users_this_cycle:
            print(f"[Search Cycle Limit] SKIPPING: Already replied to a retweet of original conversation {original_conv_id[:12]}.. in this cycle")
            continue
        
        # Check if bot has already replied to this conversation (conversation-level dedupe)
        # Check both the cache AND the context we just built
        conv_id = str(getattr(t, 'conversation_id', ''))
        if _has_replied_to_conversation_via_search(conv_id, bot_id):
            print(f"[Search] Skipping {t.id}: bot already replied to conversation {conv_id[:12]}..")
            continue
        
        # Also check the bot_replies in the context we just built (for conversations not yet cached)
        if context.get('bot_replies_in_thread'):
            print(f"[Search] Skipping {t.id}: bot already has {len(context['bot_replies_in_thread'])} replies in this conversation")
            continue
        
        # Check if this is a retweet and we've already replied to the original tweet's conversation
        reply_target = context.get('reply_target_id')
        original_conv_id = context.get('original_conversation_id')
        if reply_target and str(reply_target) != str(t.id):
            # This is a retweet (reply_target is different from the current tweet)
            if has_bot_replied_to_tweet(reply_target):
                print(f"[Search] Skipping retweet {t.id}: bot already replied to retweeter's conversation {reply_target}")
                continue
            # Also check if bot replied to the ORIGINAL tweet's conversation
            if original_conv_id and _has_replied_to_conversation_via_search(original_conv_id, bot_id):
                print(f"[Search] Skipping retweet {t.id}: bot already replied to original conversation {original_conv_id[:12]}..")
                continue
        
        # skip if bot already replied in conversation (per-user or per-thread threshold)
        if per_user_threshold:
            target_author = getattr(t, 'author_id', None)
            print(f"[Search Threshold] Checking per-user threshold for user {target_author} in conversation {conv_id}")
            prior_to_user = count_bot_replies_by_user_in_conversation(conv_id, bot_id, target_author, context.get('bot_replies_in_thread'))
            print(f"[Search Threshold] User {target_author}: {prior_to_user} replies / {reply_threshold} threshold")
            if prior_to_user >= reply_threshold:
                print(f"[Search Threshold] SKIPPING {t.id}: bot already replied to user {target_author} {prior_to_user} times (threshold={reply_threshold})")
                continue
            else:
                print(f"[Search Threshold] PROCEEDING with reply to user {target_author} ({prior_to_user} < {reply_threshold})")
        else:
            prior = count_bot_replies_in_conversation(conv_id, bot_id, context.get('bot_replies_in_thread'))
            if prior >= reply_threshold:
                print(f"[Search] Skipping {t.id}: bot already replied {prior} times in thread (threshold={reply_threshold})")
                continue
        # Run models and obtain a generated reply (fact_check can return generated text when generate_only=True)
        try:
            reply_text = fact_check(get_full_text(t), t.id, context=context, generate_only=True, enable_extended_thinking=args.enable_extended_thinking)
        except Exception as e:
            print(f"[Search] Error generating reply: {e}")
            continue

        if not isinstance(reply_text, str) or not reply_text:
            print(f"[Search] No reply generated for {t.id}; skipping")
            continue

        # simple content safety heuristics (on the generated reply)
        lowered = reply_text.lower()
        if any(x in lowered for x in ["doxx", "address", "phone", "ssn", "private"]):
            print(f"[Search] Reply contains potential sensitive content; queuing for review")
            queue_for_approval({"tweet_id": t.id, "text": reply_text, "reason": "sensitive"})
            continue

        # dedupe check
        if _is_duplicate(reply_text):
            print(f"[Search] Duplicate reply detected; skipping")
            continue

        # daily cap check again per candidate
        today_count = _get_today_count()
        if today_count >= int(args.search_daily_cap):
            print(f"[Search] Daily cap reached during processing; stopping")
            break

        # If human approval enabled, queue and continue
        if args.enable_human_approval:
            queue_for_approval({"tweet_id": t.id, "text": reply_text, "context_summary": get_full_text(t)[:300]})
            print(f"[Search] Queued reply for human approval: tweet {t.id}")
            continue

        # Post reply (respect dryrun)
        if args.dryrun:
            print(f"[Search dryrun] Would reply to {t.id}: {reply_text[:200]}")
        else:
            # Prefer context-provided reply target (e.g., retweeter's tweet id) when available
            try:
                reply_target = context.get('reply_target_id') if context and context.get('reply_target_id') else (getattr(t, 'id', None) if hasattr(t, 'id') else (t.get('id') if isinstance(t, dict) else None))
            except Exception:
                reply_target = (getattr(t, 'id', None) if hasattr(t, 'id') else (t.get('id') if isinstance(t, dict) else None))
            # post and track
            posted = post_reply(reply_target, reply_text, conversation_id=conv_id)
            if posted == 'done!':
                # Track that we replied to this user in this cycle
                replied_users_this_cycle.add(tweet_author)
                print(f"[Search Cycle Limit] Replied to user {tweet_author}, now in cycle tracking ({len(replied_users_this_cycle)} users total)")
                
                # Also track the original conversation ID if this is a retweet, to prevent multiple replies to different retweets of the same original
                original_conv_id = context.get('original_conversation_id')
                if original_conv_id:
                    replied_users_this_cycle.add(original_conv_id)
                    print(f"[Search Cycle Limit] Also tracking original conversation {original_conv_id[:12]}.. to prevent duplicate retweet replies")
                
                _add_sent_hash(reply_text)
                _increment_daily_count()
                write_last_search_id(search_term, t.id)
                # brief pause between posts
                time.sleep(5)
            elif posted == 'forbidden':
                print(f"[Search] Reply forbidden for tweet {t.id} — advancing cursor to skip next cycle")
                write_last_search_id(search_term, t.id)
                continue
            elif posted == 'delay!':
                backoff_multiplier *= 2
                print(f"[Search] Post rate-limited, backing off")
                # Advance the since_id cursor so we don't re-process this tweet next cycle
                write_last_search_id(search_term, t.id)
                return


def _get_followed_today_count():
    """Get count of followed-user replies posted today"""
    data = {}
    if os.path.exists(FOLLOWED_USERS_REPLY_COUNT_FILE):
        try:
            with open(FOLLOWED_USERS_REPLY_COUNT_FILE, 'r') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    today_str = datetime.datetime.now().strftime('%Y-%m-%d')
    return data.get(today_str, 0)

def _increment_followed_daily_count():
    """Increment the followed-user reply count for today"""
    data = {}
    if os.path.exists(FOLLOWED_USERS_REPLY_COUNT_FILE):
        try:
            with open(FOLLOWED_USERS_REPLY_COUNT_FILE, 'r') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    today_str = datetime.datetime.now().strftime('%Y-%m-%d')
    data[today_str] = data.get(today_str, 0) + 1
    try:
        with _atomic_open(FOLLOWED_USERS_REPLY_COUNT_FILE) as f:
            json.dump(data, f, indent=2)
    except IOError as e:
        print(f"[Followed] Error saving reply count: {e}")

def _get_rotation_state():
    """Get rotation state for followed users (which user to check next)"""
    if os.path.exists(FOLLOWED_USERS_ROTATION_FILE):
        try:
            with open(FOLLOWED_USERS_ROTATION_FILE, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {"last_index": 0, "last_checked": datetime.datetime.now().isoformat()}

def _save_rotation_state(state):
    """Save rotation state"""
    try:
        with _atomic_open(FOLLOWED_USERS_ROTATION_FILE) as f:
            json.dump(state, f, indent=2)
    except IOError as e:
        print(f"[Followed] Error saving rotation state: {e}")

def fetch_and_process_followed_users():
    """
    Periodically check tweets from followed users and reply to them with rotation.
    Uses same pipeline as search with safeguards: daily cap, dedupe, threshold checks.
    Implements rotation so not all users are checked every cycle.
    """
    global backoff_multiplier
    
    # Check if feature is enabled
    if not getattr(args, 'check_followed_users', False):
        return
    
    # Track users we've already replied to in this cycle (limit 1 reply per user per cycle)
    replied_users_this_cycle = set()
    
    # Get list of followed users (sorted for consistent rotation)
    followed_users = sorted(list(get_followed_users()))
    if not followed_users:
        print("[Followed] No followed users found")
        return
    
    print(f"[Followed] Total followed users: {len(followed_users)}")
    
    # Check separate daily cap for followed users (uses same dynamic cap logic as search)
    today_count = _get_followed_today_count()
    max_daily_cap = getattr(args, 'followed_users_daily_cap', 10)
    start_time = args.cap_increase_time
    interval_hours = int(args.search_cap_interval_hours)
    current_cap = get_current_search_cap(max_daily_cap, interval_hours, start_time)
    print(f"[Followed] Today's followed-user replies: {today_count}/{current_cap} (max: {max_daily_cap}, increases every {interval_hours}h starting at {start_time})")
    if today_count >= current_cap:
        print(f"[Followed] Current cap reached ({today_count}/{current_cap}), skipping")
        return
    daily_cap = current_cap  # Use current dynamic cap for subsequent checks
    
    # Load rotation state
    rotation_state = _get_rotation_state()
    last_index = rotation_state.get('last_index', 0)
    users_per_cycle = getattr(args, 'followed_users_per_cycle', 3)
    
    # Rotate through followed users
    total_users = len(followed_users)
    start_index = last_index % total_users
    end_index = (start_index + users_per_cycle) % total_users
    
    if end_index > start_index:
        users_to_check = followed_users[start_index:end_index]
    else:
        # Wrap around
        users_to_check = followed_users[start_index:] + followed_users[:end_index]
    
    print(f"[Followed] Checking {len(users_to_check)} of {total_users} followed users (rotation index: {start_index})")
    print(f"[Followed] Users in this cycle: {users_to_check}")
    
    # Load last checked tweet IDs per user
    last_checked = {}
    if os.path.exists(FOLLOWED_USERS_LAST_CHECK_FILE):
        try:
            with open(FOLLOWED_USERS_LAST_CHECK_FILE, 'r') as f:
                last_checked = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"[Followed] Error loading last checked file: {e}")
    
    bot_id = BOT_USER_ID
    max_tweets_per_user = getattr(args, 'followed_users_max_tweets', 5)
    
    # Check each followed user in rotation
    for user_id in users_to_check:
        # In-loop cap check
        today_count = _get_followed_today_count()
        if today_count >= daily_cap:
            print(f"[Followed] Cap reached during processing ({today_count}/{daily_cap}), stopping")
            break
        
        try:
            # Fetch recent tweets from this user
            since_id = last_checked.get(str(user_id))
            print(f"[Followed] Fetching tweets from user {user_id} (since_id={since_id})")
            
            resp = read_client.get_users_tweets(
                id=user_id,
                since_id=since_id,
                max_results=min(max_tweets_per_user, 100),
                tweet_fields=["id", "text", "conversation_id", "in_reply_to_user_id", "author_id", "referenced_tweets", "attachments", "entities"],
                expansions=["referenced_tweets.id", "attachments.media_keys", "author_id"],
                media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"],
                user_fields=["username"]
            )
            
            if not resp or not getattr(resp, 'data', None):
                print(f"[Followed] No new tweets from user {user_id}")
                continue
            
            print(f"[Followed] Found {len(resp.data)} tweets from user {user_id}")
            
            # Process tweets from oldest to newest
            for t in resp.data[::-1]:
                # In-loop cap check
                today_count = _get_followed_today_count()
                if today_count >= daily_cap:
                    print(f"[Followed] Cap reached during tweet processing ({today_count}/{daily_cap}), stopping")
                    break
                
                # Build full context
                context = get_tweet_context(t, resp.includes if hasattr(resp, 'includes') else None, bot_username=username if 'username' in globals() else None)
                context['mention'] = t
                context['context_instructions'] = (
                    "\nPrompt: Appropriately respond to this tweet from someone you follow."
                    "- IMPORTANT:Do NOT impersonate other users or answer on their behalf."
                    "- If you detect satire respond humorously"

                )
                
                # Don't reply to our own tweets
                tweet_author = str(getattr(t, 'author_id', ''))
                if bot_id and tweet_author == str(bot_id):
                    print(f"[Followed] Skipping self tweet {t.id}")
                    continue
                
                # Skip retweets - we only reply to original content
                if context.get('is_retweet'):
                    print(f"[Followed] Skipping retweet {t.id}")
                    continue
                
                # CRITICAL: Check if we've already replied to this EXACT tweet ID before
                if has_bot_replied_to_specific_tweet_id(t.id):
                    print(f"[Followed] Skipping {t.id}: bot already replied to this specific tweet")
                    continue
                
                # Check if we've already replied to this user in this cycle
                if tweet_author in replied_users_this_cycle:
                    print(f"[Followed Cycle Limit] SKIPPING: Already replied to user {tweet_author} in this cycle")
                    continue
                
                # For retweets, also check if we've already replied to ANY retweet of the same original tweet in this cycle
                original_conv_id = context.get('original_conversation_id')
                if original_conv_id and original_conv_id in replied_users_this_cycle:
                    print(f"[Followed Cycle Limit] SKIPPING: Already replied to a retweet of original conversation {original_conv_id[:12]}.. in this cycle")
                    continue
                
                # Check if bot already replied to this conversation
                conv_id = str(getattr(t, 'conversation_id', ''))
                if _has_replied_to_conversation_via_search(conv_id, bot_id):
                    print(f"[Followed] Skipping {t.id}: bot already replied to conversation {conv_id[:12]}..")
                    continue
                
                if context.get('bot_replies_in_thread'):
                    print(f"[Followed] Skipping {t.id}: bot already has {len(context['bot_replies_in_thread'])} replies in conversation")
                    continue
                
                # Check reply thresholds
                if per_user_threshold:
                    target_author = getattr(t, 'author_id', None)
                    prior_to_user = count_bot_replies_by_user_in_conversation(conv_id, bot_id, target_author, context.get('bot_replies_in_thread'))
                    if prior_to_user >= reply_threshold:
                        print(f"[Followed] Skipping {t.id}: already replied to user {target_author} {prior_to_user} times")
                        continue
                else:
                    prior = count_bot_replies_in_conversation(conv_id, bot_id, context.get('bot_replies_in_thread'))
                    if prior >= reply_threshold:
                        print(f"[Followed] Skipping {t.id}: already replied {prior} times in thread")
                        continue
                
                # Generate reply
                try:
                    reply_text = fact_check(get_full_text(t), t.id, context=context, generate_only=True, enable_extended_thinking=args.enable_extended_thinking)
                except Exception as e:
                    print(f"[Followed] Error generating reply: {e}")
                    continue
                
                if not isinstance(reply_text, str) or not reply_text:
                    print(f"[Followed] No reply generated for {t.id}; skipping")
                    continue
                
                # Content safety check
                lowered = reply_text.lower()
                if any(x in lowered for x in ["doxx", "address", "phone", "ssn", "private"]):
                    print(f"[Followed] Reply contains sensitive content; queuing for review")
                    queue_for_approval({"tweet_id": t.id, "text": reply_text, "reason": "sensitive"})
                    continue
                
                # Dedupe check
                if _is_duplicate(reply_text):
                    print(f"[Followed] Duplicate reply detected; skipping")
                    continue
                
                # Final cap check
                today_count = _get_followed_today_count()
                if today_count >= daily_cap:
                    print(f"[Followed] Cap reached before posting; stopping")
                    break
                
                # Human approval queue if enabled
                if args.enable_human_approval:
                    queue_for_approval({"tweet_id": t.id, "text": reply_text, "context_summary": get_full_text(t)[:300]})
                    print(f"[Followed] Queued reply for approval: tweet {t.id}")
                    continue
                
                # Post reply (respect dryrun)
                if args.dryrun:
                    print(f"[Followed dryrun] Would reply to {t.id}: {reply_text[:200]}")
                else:
                    reply_target = context.get('reply_target_id') if context and context.get('reply_target_id') else t.id
                    posted = post_reply(reply_target, reply_text, conversation_id=conv_id)
                    if posted == 'done!':
                        # Track that we replied to this user in this cycle
                        replied_users_this_cycle.add(tweet_author)
                        print(f"[Followed Cycle Limit] Replied to user {tweet_author}, now in cycle tracking ({len(replied_users_this_cycle)} users total)")
                        
                        # Also track the original conversation ID if this is a retweet
                        original_conv_id = context.get('original_conversation_id')
                        if original_conv_id:
                            replied_users_this_cycle.add(original_conv_id)
                            print(f"[Followed Cycle Limit] Also tracking original conversation {original_conv_id[:12]}.. to prevent duplicate retweet replies")
                        
                        _add_sent_hash(reply_text)
                        _increment_followed_daily_count()
                        # Update last checked ID for this user
                        last_checked[str(user_id)] = str(t.id)
                        try:
                            with _atomic_open(FOLLOWED_USERS_LAST_CHECK_FILE) as f:
                                json.dump(last_checked, f, indent=2)
                            print(f"[Followed] Successfully replied to user {user_id}, tweet {t.id}")
                        except IOError as e:
                            print(f"[Followed] Error saving last checked file: {e}")
                        time.sleep(5)  # Brief pause between posts
                        # CRITICAL: Break inner loop after first successful reply to this user
                        break  # Move to next user after replying once
                    elif posted == 'forbidden':
                        print(f"[Followed] Reply forbidden for tweet {t.id} — advancing cursor to skip next cycle")
                        last_checked[str(user_id)] = str(t.id)
                        try:
                            with _atomic_open(FOLLOWED_USERS_LAST_CHECK_FILE) as f:
                                json.dump(last_checked, f, indent=2)
                        except IOError as e:
                            print(f"[Followed] Error saving last checked file: {e}")
                        break  # Move to next user
                    elif posted == 'delay!':
                        backoff_multiplier *= 2
                        print(f"[Followed] Post rate-limited, backing off")
                        return
        
        except tweepy.TweepyException as e:
            print(f"[Followed] API error for user {user_id}: {e}")
            backoff_multiplier += 1
            continue
        except Exception as e:
            print(f"[Followed] Unexpected error for user {user_id}: {e}")
            continue
    
    # Update rotation state for next cycle
    new_index = (start_index + users_per_cycle) % total_users
    _save_rotation_state({
        "last_index": new_index,
        "last_checked": datetime.datetime.now().isoformat()
    })
    print(f"[Followed] Rotation complete, next cycle will start at index {new_index}")


def load_bot_tweets(verbose=True):
    """Load stored bot tweets from JSON file"""
    if os.path.exists(TWEETS_FILE):
        try:
            with open(TWEETS_FILE, 'r') as f:
                tweets = json.load(f)
                if verbose:
                    print(f"[Tweet Storage] Loaded {len(tweets)} stored tweets from {TWEETS_FILE}")
                return tweets
        except json.JSONDecodeError:
            if verbose:
                print(f"[Tweet Storage] Error reading {TWEETS_FILE}, starting fresh")
    else:
        if verbose:
            print(f"[Tweet Storage] No existing {TWEETS_FILE} found, starting fresh")
    return {}

def load_ancestor_chains():
    """Load the ancestor chain cache if present and return as a dict.
    Keys are conversation_id (as strings) -> dict with 'chain': list of entries, and optionally other context like 'thread_tweets', 'bot_replies'.
    """
    if os.path.exists(ANCESTOR_CHAIN_FILE):
        try:
            with open(ANCESTOR_CHAIN_FILE, 'r') as f:
                chains = json.load(f)
                # ensure keys are strings
                return {str(k): v for k, v in chains.items()}
        except Exception as e:
            print(f"[Ancestor Cache] Error loading {ANCESTOR_CHAIN_FILE}: {e}")
    return {}

def save_ancestor_chain(conversation_id, chain, additional_context=None):
    # Try to load existing chains
    chains = {}
    load_failed = False
    if os.path.exists(ANCESTOR_CHAIN_FILE):
        try:
            with open(ANCESTOR_CHAIN_FILE, 'r') as f:
                chains = json.load(f)
                chains = {str(k): v for k, v in chains.items()}
        except Exception as e:
            print(f"[Ancestor Cache] ERROR loading {ANCESTOR_CHAIN_FILE}: {e}")
            print(f"[Ancestor Cache] CRITICAL: Cannot save - file is corrupted. Creating backup.")
            load_failed = True
            # Create backup of corrupted file
            import shutil
            backup_name = f"{ANCESTOR_CHAIN_FILE}.corrupted.{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
            try:
                shutil.copy2(ANCESTOR_CHAIN_FILE, backup_name)
                print(f"[Ancestor Cache] Corrupted file backed up to: {backup_name}")
            except Exception as backup_error:
                print(f"[Ancestor Cache] Failed to create backup: {backup_error}")
            # ABORT - do not overwrite corrupted data
            print(f"[Ancestor Cache] ABORTING save to prevent data loss. Fix {ANCESTOR_CHAIN_FILE} manually.")
            return
    
    # Convert chain to serializable format
    serializable_chain = []
    for entry in chain:
        tweet_dict = tweet_to_dict(entry["tweet"])
        quoted_dicts = [tweet_to_dict(qt) for qt in entry["quoted_tweets"]]
        media = entry.get("media", [])  # Media should already be serializable
        username = entry.get("username")  # Get username if present
        
        chain_entry = {"tweet": tweet_dict, "quoted_tweets": quoted_dicts, "media": media}
        if username:
            chain_entry["username"] = username  # Preserve username in cache
        serializable_chain.append(chain_entry)
    cache_entry = {"chain": serializable_chain}
    if additional_context:
        # Recursively convert any Tweet objects in additional_context to dicts
        def deep_convert(obj, depth=0):
            """Recursively convert Tweet objects to dicts in nested structures"""
            indent = "  " * depth
            # Check types in correct order - basic types first, then complex
            if obj is None:
                return None
            elif isinstance(obj, (str, int, float, bool)):
                return obj
            elif isinstance(obj, list):
                # Recursively process list items
                return [deep_convert(item, depth+1) for item in obj]
            elif isinstance(obj, dict):
                # Recursively process dict values
                return {k: deep_convert(v, depth+1) for k, v in obj.items()}
            elif hasattr(obj, '__dict__'):
                # This is an object (like Tweet) - convert it
                print(f"[Ancestor Cache]{indent} Converting object of type {type(obj).__name__} to dict")
                return tweet_to_dict(obj)
            else:
                # Unknown type - should not happen
                print(f"[Ancestor Cache]{indent} WARNING: Unknown type {type(obj).__name__}, attempting conversion")
                try:
                    return tweet_to_dict(obj)
                except:
                    return str(obj)
        
        serialized_additional = {}
        for key, value in additional_context.items():
            serialized_additional[key] = deep_convert(value)
        cache_entry.update(serialized_additional)

    chains[str(conversation_id)] = cache_entry
    if len(chains) > MAX_ANCESTOR_CHAINS:
        # Remove oldest conversations (keep most recent)
        sorted_chains = sorted(chains.items(), key=lambda x: x[0], reverse=True)
        chains = dict(sorted_chains[:MAX_ANCESTOR_CHAINS])
    
    # Test serialization BEFORE writing to file to prevent corruption
    try:
        test_json = json.dumps(chains)
    except Exception as e:
        print(f"[Ancestor Cache] CRITICAL: Cannot serialize chains to JSON: {e}")
        print(f"[Ancestor Cache] ABORTING save to prevent file corruption.")
        print(f"[Ancestor Cache] Problem with conversation {conversation_id}")
        
        # Debug: Try to find which conversation has the problem
        print(f"[Ancestor Cache] Testing each conversation individually...")
        for conv_id, conv_data in chains.items():
            try:
                json.dumps({conv_id: conv_data})
                print(f"[Ancestor Cache]   Conversation {conv_id}: OK")
            except Exception as conv_e:
                print(f"[Ancestor Cache]   Conversation {conv_id}: FAILED - {conv_e}")
                # Try to find which key in the conversation data
                if isinstance(conv_data, dict):
                    for key, value in conv_data.items():
                        try:
                            json.dumps({key: value})
                            print(f"[Ancestor Cache]     Key '{key}': OK")
                        except Exception as key_e:
                            print(f"[Ancestor Cache]     Key '{key}': FAILED - {key_e}")
                            print(f"[Ancestor Cache]     Key '{key}' type: {type(value)}")
                            if isinstance(value, list) and len(value) > 0:
                                print(f"[Ancestor Cache]     First item type: {type(value[0])}")
        
        import traceback
        traceback.print_exc()
        return
    
    # Only write if serialization test passed
    try:
        with _atomic_open(ANCESTOR_CHAIN_FILE) as f:
            json.dump(chains, f, indent=2)
    except Exception as e:
        print(f"Error saving ancestor chain cache: {e}")

def count_bot_replies_in_conversation(conversation_id, bot_user_id, api_bot_replies=None):
    """Count prior bot replies for a conversation using existing JSON caches and optional API results.

    - conversation_id: the conversation id (may be int/str)
    - bot_user_id: the bot's numeric id (int or str)
    - api_bot_replies: optional list of Tweepy tweet objects from API (context['bot_replies_in_thread'])
    Returns integer count.
    """
    if not conversation_id:
        return 0
    cid = str(conversation_id)
    count = 0
    bot_tweets = load_bot_tweets()  # keys are tweet ids (strings)

    # Check ancestor chain cache
    chains = load_ancestor_chains()
    cached_data = chains.get(cid)
    if cached_data:
        # Handle both old format (direct list) and new format (dict with 'chain')
        chain = cached_data.get('chain', cached_data) if isinstance(cached_data, dict) else cached_data
        for entry in chain:
            # entry was saved as {'tweet': tweet_dict, 'quoted_tweets': [...], 'media': [...]}
            t = entry.get('tweet', {})
            tid = str(t.get('id')) if isinstance(t, dict) and t.get('id') is not None else None
            author = str(t.get('author_id')) if isinstance(t, dict) and t.get('author_id') is not None else None
            if tid and tid in bot_tweets:
                count += 1
            elif author and bot_user_id and str(author) == str(bot_user_id):
                count += 1

        # Check cached bot replies if available
        if isinstance(cached_data, dict) and 'bot_replies' in cached_data:
            for br in cached_data['bot_replies']:
                # Parse bot_reply entry (handles corrupted stringified dicts)
                br = parse_bot_reply_entry(br)
                if not br or not isinstance(br, dict):
                    continue
                
                br_id = str(br.get('id')) if br.get('id') is not None else None
                br_author = str(br.get('author_id')) if br.get('author_id') is not None else None
                if br_id and br_id in bot_tweets:
                    count += 1
                elif br_author and str(br_author) == str(bot_user_id):
                    count += 1

    # Fallback: check API-provided bot replies (if any)
    if api_bot_replies:
        for br in api_bot_replies:
            # br may be a Tweepy object or dict
            br_id = br.get('id') if isinstance(br, dict) else getattr(br, 'id', None)
            br_author = br.get('author_id') if isinstance(br, dict) else getattr(br, 'author_id', None)
            if br_id and str(br_id) in bot_tweets:
                count += 1
            elif br_author and str(br_author) == str(bot_user_id):
                count += 1

    return count


def count_bot_replies_by_user_in_conversation(conversation_id, bot_user_id, target_user_id, api_bot_replies=None):
    """Count how many times the bot has replied to a specific user inside a conversation.

    This inspects the ancestor_chain cache, any cached bot_replies, and optional API-provided
    bot replies. It counts bot-authored tweets whose in_reply_to_user_id (or referenced parent)
    equals the target_user_id.
    """
    if not conversation_id or not target_user_id:
        print(f"[Per-User Count] Missing conversation_id or target_user_id, returning 0")
        return 0
    cid = str(conversation_id)
    counted_tweet_ids = set()  # Track which tweet IDs we've already counted to avoid duplicates
    bot_tweets = load_bot_tweets()
    
    print(f"[Per-User Count] Checking replies to user {target_user_id} in conversation {cid}")

    # Check ancestor chain cache
    chains = load_ancestor_chains()
    cached_data = chains.get(cid)
    if cached_data:
        chain = cached_data.get('chain', cached_data) if isinstance(cached_data, dict) else cached_data
        print(f"[Per-User Count] Found cached chain with {len(chain)} entries")
        for entry in chain:
            t = entry.get('tweet', {})
            # t may be a dict saved by tweet_to_dict
            t_author = str(t.get('author_id')) if isinstance(t, dict) and t.get('author_id') is not None else None
            t_in_reply_to = str(t.get('in_reply_to_user_id')) if isinstance(t, dict) and t.get('in_reply_to_user_id') is not None else None
            tid = str(t.get('id')) if isinstance(t, dict) and t.get('id') is not None else None
            
            # Debug each entry
            if t_author and str(t_author) == str(bot_user_id):
                print(f"[Per-User Count] Found bot tweet {tid}, in_reply_to_user_id={t_in_reply_to}, target={target_user_id}")
            
            # Check if this is a bot tweet replying to target user
            # Method 1: Has explicit author_id matching bot
            is_bot_tweet_method1 = (t_author and bot_user_id and str(t_author) == str(bot_user_id))
            # Method 2: Tweet ID is in bot_tweets.json (works even if author_id is None)
            is_bot_tweet_method2 = (tid and tid in bot_tweets)
            
            if (is_bot_tweet_method1 or is_bot_tweet_method2) and t_in_reply_to and str(t_in_reply_to) == str(target_user_id):
                if tid and tid not in counted_tweet_ids:  # Only count if not already counted
                    counted_tweet_ids.add(tid)
                    print(f"[Per-User Count] Counted bot reply {tid} to user {target_user_id} (count now: {len(counted_tweet_ids)})")

        # Also inspect cached bot_replies list if present
        if isinstance(cached_data, dict) and 'bot_replies' in cached_data:
            print(f"[Per-User Count] Checking cached bot_replies list ({len(cached_data['bot_replies'])} entries)")
            for br in cached_data['bot_replies']:
                # Parse bot_reply entry (handles corrupted stringified dicts)
                br = parse_bot_reply_entry(br)
                if not br:
                    continue
                
                if isinstance(br, dict):
                    br_author = str(br.get('author_id')) if br.get('author_id') is not None else None
                    br_in_reply_to = str(br.get('in_reply_to_user_id')) if br.get('in_reply_to_user_id') is not None else None
                    br_id = str(br.get('id')) if br.get('id') is not None else None
                    if br_author and bot_user_id and str(br_author) == str(bot_user_id) and br_in_reply_to and str(br_in_reply_to) == str(target_user_id):
                        if br_id and br_id not in counted_tweet_ids and (br_id is None or br_id in bot_tweets):
                            counted_tweet_ids.add(br_id)
                            print(f"[Per-User Count] Counted bot reply {br_id} from cached bot_replies (count now: {len(counted_tweet_ids)})")
                else:
                    # Tweepy object - try getattr
                    br_author = getattr(br, 'author_id', None)
                    br_in_reply_to = getattr(br, 'in_reply_to_user_id', None)
                    br_id = str(getattr(br, 'id', None)) if getattr(br, 'id', None) is not None else None
                    if br_author and bot_user_id and str(br_author) == str(bot_user_id) and br_in_reply_to and str(br_in_reply_to) == str(target_user_id):
                        if br_id and br_id not in counted_tweet_ids and (br_id is None or br_id in bot_tweets):
                            counted_tweet_ids.add(br_id)
                            print(f"[Per-User Count] Counted bot reply {br_id} from cached bot_replies (count now: {len(counted_tweet_ids)})")
    else:
        print(f"[Per-User Count] No cached data found for conversation {cid}")

    # Check API-provided bot replies if any
    if api_bot_replies:
        print(f"[Per-User Count] Checking API-provided bot replies ({len(api_bot_replies)} entries)")
        for br in api_bot_replies:
            # br may be a Tweepy object or dict
            br_author = br.get('author_id') if isinstance(br, dict) else getattr(br, 'author_id', None)
            br_in_reply_to = None
            if isinstance(br, dict):
                br_in_reply_to = br.get('in_reply_to_user_id')
            else:
                br_in_reply_to = getattr(br, 'in_reply_to_user_id', None)
            br_id = br.get('id') if isinstance(br, dict) else getattr(br, 'id', None)
            br_id_str = str(br_id) if br_id is not None else None
            if br_author and bot_user_id and str(br_author) == str(bot_user_id) and br_in_reply_to and str(br_in_reply_to) == str(target_user_id):
                if br_id_str and br_id_str not in counted_tweet_ids and (br_id is None or br_id_str in bot_tweets):
                    counted_tweet_ids.add(br_id_str)
                    print(f"[Per-User Count] Counted bot reply {br_id_str} from API results (count now: {len(counted_tweet_ids)})")

    count = len(counted_tweet_ids)
    print(f"[Per-User Count] FINAL COUNT: {count} unique replies to user {target_user_id} in conversation {cid}")
    return count

def save_bot_tweet(tweet_id, full_content):
    """Save bot tweet content to JSON file without letting CN entries evict replies."""
    tweets = load_bot_tweets()
    tweets[str(tweet_id)] = full_content

    # Community Note tracking IDs use a ``cn_`` prefix while replies and
    # reflections use numeric X snowflake IDs. Prune each group independently:
    # reverse lexicographic sorting previously kept cn_ entries first and dropped
    # every numeric reply/reflection once the CN group reached the cache limit.
    metadata = {key: value for key, value in tweets.items() if str(key).startswith('_')}
    normal_tweets = {key: value for key, value in tweets.items() if str(key).isdigit()}
    cn_tweets = {key: value for key, value in tweets.items() if str(key).startswith('cn_')}

    if len(normal_tweets) > MAX_BOT_TWEETS:
        # X snowflake IDs increase over time, so keep the newest normal tweets.
        normal_tweets = dict(sorted(normal_tweets.items(), key=lambda item: int(item[0]), reverse=True)[:MAX_BOT_TWEETS])
    if len(cn_tweets) > MAX_BOT_TWEETS:
        # cn_<snowflake> IDs retain the same chronological ordering by suffix.
        cn_tweets = dict(sorted(cn_tweets.items(), key=lambda item: int(item[0][3:]), reverse=True)[:MAX_BOT_TWEETS])

    tweets = {**normal_tweets, **cn_tweets, **metadata}
    try:
        with _atomic_open(TWEETS_FILE) as f:
            json.dump(tweets, f, indent=2)
            print(f"[Tweet Storage] Successfully saved tweet {tweet_id} (content length: {len(full_content)})")
    except IOError as e:
        print(f"[Tweet Storage] Error saving tweet to {TWEETS_FILE}: {e}")

def get_bot_tweet_content(tweet_id, verbose=True):
    """Retrieve full content of a bot tweet if available"""
    tweets = load_bot_tweets(verbose=verbose)
    content = tweets.get(str(tweet_id))
    if verbose:
        if content:
            print(f"[Tweet Storage] Retrieved stored content for tweet {tweet_id} (length: {len(content)})")
        else:
            print(f"[Tweet Storage] No stored content found for tweet {tweet_id}")
    return content

def get_user_reply_counts():
    """
    Count how many times each user has @mentioned the bot.
    Only counts tweets that contain an @mention of the bot's username in the text.
    This includes both direct mentions and replies that tag the bot.
    Returns dict: {user_id: mention_count}
    
    Uses combined data from ancestor_chains.json and bot_tweets.json to ensure
    accurate counting even when ancestor_id fields are missing.
    """
    user_counts = {}
    
    # Load ancestor chains which contain all conversation data
    try:
        with open(ANCESTOR_CHAIN_FILE, 'r') as f:
            chains = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        print("[Auto-Follow] No ancestor chains found")
        return user_counts
    
    # Load bot tweets for fallback identification
    bot_tweets = load_bot_tweets()
    bot_id = str(getid())
    
    # Get bot username for mention checking (global variable from main())
    bot_username = username.lower() if 'username' in globals() else 'consenseai'
    
    for conv_id, conv_data in chains.items():
        # Handle both dict format (new) and list format (legacy)
        if isinstance(conv_data, dict):
            chain = conv_data.get('chain', [])
            bot_replies = conv_data.get('bot_replies', [])
        else:
            chain = conv_data
            bot_replies = []
        
        # Track which tweets are bot replies using two methods:
        # Method 1: author_id matches bot_id
        # Method 2: tweet_id exists in bot_tweets.json
        bot_reply_ids = set()
        for entry in chain:
            if not entry or not isinstance(entry, dict):
                continue
            tweet = entry.get('tweet')
            if not tweet:
                continue
            
            # Handle both dict and string representations
            if isinstance(tweet, str):
                try:
                    import ast
                    tweet = ast.literal_eval(tweet)
                except:
                    continue
            
            tweet_id = str(tweet.get('id')) if isinstance(tweet, dict) and tweet.get('id') else None
            author_id = str(tweet.get('author_id')) if isinstance(tweet, dict) and tweet.get('author_id') else None
            
            # Mark as bot reply if either method confirms it
            if (author_id and author_id == bot_id) or (tweet_id and tweet_id in bot_tweets):
                if tweet_id:
                    bot_reply_ids.add(tweet_id)
        
        # Also check bot_replies list
        for br in bot_replies:
            # Parse bot_reply entry (handles corrupted stringified dicts)
            br = parse_bot_reply_entry(br)
            if not br:
                continue
            
            if not isinstance(br, dict):
                continue
                
            br_id = str(br.get('id')) if br.get('id') else None
            if br_id:
                bot_reply_ids.add(br_id)
        
        # Skip conversations where bot hasn't participated
        if not bot_reply_ids:
            continue
        
        # Now count user tweets that @mention the bot
        for entry in chain:
            if not entry or not isinstance(entry, dict):
                continue
            tweet = entry.get('tweet')
            if not tweet:
                continue
            
            # Handle both dict and string representations
            if isinstance(tweet, str):
                try:
                    import ast
                    tweet = ast.literal_eval(tweet)
                except:
                    continue
            
            tweet_id = str(tweet.get('id')) if isinstance(tweet, dict) and tweet.get('id') else None
            author_id = str(tweet.get('author_id')) if isinstance(tweet, dict) and tweet.get('author_id') else None
            tweet_text = str(tweet.get('text', '')) if isinstance(tweet, dict) else ''
            
            # Count only if:
            # 1. This is NOT a bot tweet
            # 2. Has valid author_id
            # 3. Author is not the bot
            # 4. Tweet text contains @mention of the bot
            if (tweet_id not in bot_reply_ids and 
                author_id and 
                author_id != bot_id and 
                f'@{bot_username}' in tweet_text.lower()):
                user_counts[author_id] = user_counts.get(author_id, 0) + 1
    
    print(f"[Auto-Follow] Counted mentions from {len(user_counts)} unique users across {len(chains)} conversations")
    for user_id, count in sorted(user_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"[Auto-Follow] User {user_id}: {count} replies")
    return user_counts

def get_followed_users():
    """
    Load list of users we've already followed. 
    Stored in bot_tweets.json under special key '_followed_users'
    """
    tweets = load_bot_tweets()
    followed = tweets.get('_followed_users', [])
    return set(followed)

def save_followed_user(user_id):
    """Add user_id to the list of followed users in bot_tweets.json"""
    tweets = load_bot_tweets()
    followed = tweets.get('_followed_users', [])
    if user_id not in followed:
        followed.append(user_id)
        tweets['_followed_users'] = followed
        try:
            with _atomic_open(TWEETS_FILE) as f:
                json.dump(tweets, f, indent=2)
                print(f"[Auto-Follow] Saved user {user_id} to followed list")
        except IOError as e:
            print(f"[Auto-Follow] Error saving followed user: {e}")

def get_do_not_follow():
    """Load the permanent do-not-follow list (blocked/suspended accounts).
    Stored in bot_tweets.json under '_do_not_follow' and never overwritten by sync."""
    tweets = load_bot_tweets()
    return set(str(x) for x in tweets.get('_do_not_follow', []))

def save_do_not_follow(user_id):
    """Permanently mark a user_id so it is never attempted again."""
    tweets = load_bot_tweets()
    dnf = tweets.get('_do_not_follow', [])
    uid = str(user_id)
    if uid not in [str(x) for x in dnf]:
        dnf.append(uid)
        tweets['_do_not_follow'] = dnf
        try:
            with _atomic_open(TWEETS_FILE) as f:
                json.dump(tweets, f, indent=2)
            print(f"[Auto-Follow] Added user {uid} to do-not-follow list")
        except IOError as e:
            print(f"[Auto-Follow] Error saving do-not-follow entry: {e}")

def sync_followed_users_from_api():
    """
    Sync the cached followed users list with the actual following list.
    Tries X API first, falls back to twitterapi.io if that fails.
    This ensures the cache stays accurate even if users are unfollowed manually.
    """
    actual_following = set()
    
    # Try X API first (Basic tier)
    try:
        print("[Auto-Follow] Syncing followed users from X API...")
        pagination_token = None
        
        while True:
            try:
                if pagination_token:
                    response = read_client.get_users_following(id=getid(), pagination_token=pagination_token, max_results=100)
                else:
                    response = read_client.get_users_following(id=getid(), max_results=100)
                
                if response.data:
                    for user in response.data:
                        actual_following.add(str(user.id))
                
                # Check if there are more pages
                if hasattr(response, 'meta') and response.meta.get('next_token'):
                    pagination_token = response.meta['next_token']
                else:
                    break
            except tweepy.errors.TooManyRequests:
                print("[Auto-Follow] Rate limited by X API, will retry next cycle")
                return
            except (tweepy.errors.Forbidden, tweepy.errors.Unauthorized) as e:
                print(f"[Auto-Follow] X API not available: {e}")
                print("[Auto-Follow] Falling back to twitterapi.io...")
                actual_following = set()  # Clear any partial data
                break
            except Exception as e:
                print(f"[Auto-Follow] X API error: {e}")
                print("[Auto-Follow] Falling back to twitterapi.io...")
                actual_following = set()
                break
        
        # If we got data from X API, we're done
        if actual_following:
            tweets = load_bot_tweets()
            tweets['_followed_users'] = list(actual_following)
            try:
                with _atomic_open(TWEETS_FILE) as f:
                    json.dump(tweets, f, indent=2)
                print(f"[Auto-Follow] Synced {len(actual_following)} followed users from X API")
            except IOError as e:
                print(f"[Auto-Follow] Error saving synced followers: {e}")
            return
        else:
            print("[Auto-Follow] X API sync returned 0 users — skipping cache update to avoid false empty state")
            return
            
    except Exception as e:
        print(f"[Auto-Follow] Unexpected error with X API: {e}")
        print("[Auto-Follow] Falling back to twitterapi.io...")
    
    # Fallback to twitterapi.io
    try:
        api_key = keys.get('TWITTERAPIIO_KEY')
        if not api_key:
            print("[Auto-Follow] No TWITTERAPIIO_KEY found, skipping sync")
            return
        
        print("[Auto-Follow] Using twitterapi.io to sync followed users...")
        
        try:
            url = "https://api.twitterapi.io/twitter/user/followings"
            
            headers = {
                'X-API-Key': api_key
            }
            querystring = {"pageSize":"200","userName":username}
            
            response = requests.get(url, headers=headers, params=querystring, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                print(f"[Auto-Follow DEBUG] twitterapi.io response keys: {list(data.keys())}")
                
                # Extract user IDs from the response
                # Note: twitterapi.io uses 'followers' key even for the /user/followings endpoint
                users = data.get('followers', data.get('followings', data.get('users', data.get('data', []))))
                if isinstance(data, list):
                    users = data
                
                print(f"[Auto-Follow DEBUG] Found {len(users) if isinstance(users, list) else 0} users in response")
                    
                for user in users:
                    if isinstance(user, dict):
                        # The 'id' field contains the user ID as a string
                        user_id = user.get('id') or user.get('id_str')
                        if user_id:
                            actual_following.add(str(user_id))
                            print(f"[Auto-Follow DEBUG] Added user {user_id} (name: {user.get('userName', 'unknown')}) to following list")
                    elif isinstance(user, str):
                        actual_following.add(str(user))
                        print(f"[Auto-Follow DEBUG] Added user {user} to following list")
                
            elif response.status_code == 429:
                print("[Auto-Follow] Rate limited by twitterapi.io, will retry next cycle")
                return
            else:
                print(f"[Auto-Follow] twitterapi.io returned status {response.status_code}: {response.text[:200]}")
                return
                
        except requests.exceptions.RequestException as e:
            print(f"[Auto-Follow] Network error fetching following list: {e}")
            return
        except Exception as e:
            print(f"[Auto-Follow] Error parsing following list: {e}")
            return
        
        # Update the cache with the actual list — but only if we got real data
        if not actual_following:
            print("[Auto-Follow] twitterapi.io sync returned 0 users — skipping cache update to avoid false empty state")
            return

        tweets = load_bot_tweets()
        tweets['_followed_users'] = list(actual_following)
        
        try:
            with _atomic_open(TWEETS_FILE) as f:
                json.dump(tweets, f, indent=2)
            print(f"[Auto-Follow] Synced {len(actual_following)} followed users from twitterapi.io")
        except IOError as e:
            print(f"[Auto-Follow] Error saving synced followers: {e}")
            
    except Exception as e:
        print(f"[Auto-Follow] Error syncing followed users: {e}")

def follow_user(user_id):
    """
    Follow a user via Twitter API.
    Returns True if successful, False otherwise.
    """
    try:
        # Use Tweepy v2 Client method
        post_client.follow_user(target_user_id=user_id)
        print(f"[Auto-Follow] Successfully followed user {user_id}")
        return True
    except tweepy.errors.Forbidden as e:
        # Already following or user has blocked us
        print(f"[Auto-Follow] Cannot follow user {user_id}: {e}")
        return False
    except tweepy.errors.TooManyRequests:
        print(f"[Auto-Follow] Rate limited on follow request for user {user_id}")
        return False
    except tweepy.errors.BadRequest as e:
        # Blocked, suspended, or otherwise permanently unfollowable — never retry
        print(f"[Auto-Follow] Bad request for user {user_id} (blocked/suspended): {e}")
        save_do_not_follow(user_id)
        return False
    except Exception as e:
        err_str = str(e)
        if '400' in err_str:
            print(f"[Auto-Follow] 400 error for user {user_id} (blocked/suspended): {e}")
            save_do_not_follow(user_id)
        else:
            print(f"[Auto-Follow] Error following user {user_id}: {e}")
        return False

def check_and_follow_active_users(min_replies=3):
    """
    Check for users with min_replies or more interactions and follow them.
    Called during reflection cycle.
    """
    print(f"[Auto-Follow] Checking for users with {min_replies}+ replies to follow...")
    
    user_counts = get_user_reply_counts()
    already_followed = get_followed_users()
    do_not_follow = get_do_not_follow()
    
    # DEBUG: Print all user counts with details
    print(f"[Auto-Follow DEBUG] All user reply counts: {user_counts}")
    print(f"[Auto-Follow DEBUG] Already followed: {already_followed}")
    print(f"[Auto-Follow DEBUG] Do-not-follow list: {do_not_follow}")
    
    # Show each user's status
    for uid, count in sorted(user_counts.items(), key=lambda x: x[1], reverse=True):
        if uid in already_followed:
            status = "already followed"
        elif uid in do_not_follow:
            status = "do-not-follow (blocked/suspended)"
        elif count >= min_replies:
            status = f"WILL FOLLOW (has {count} >= {min_replies})"
        else:
            status = f"not enough replies ({count} < {min_replies})"
        print(f"[Auto-Follow DEBUG] User {uid}: {count} replies - {status}")
    
    # Filter to users with enough replies who we haven't followed yet and aren't blocked
    to_follow = {uid: count for uid, count in user_counts.items() 
                 if count >= min_replies and uid not in already_followed and uid not in do_not_follow}
    
    if not to_follow:
        print(f"[Auto-Follow] No new users to follow (checked {len(user_counts)} users, {len(already_followed)} already followed)")
        return
    
    print(f"[Auto-Follow] Found {len(to_follow)} users to follow: {to_follow}")
    
    # Cap follows per cycle to avoid triggering spam detection
    MAX_FOLLOWS_PER_CYCLE = 5
    to_follow_this_cycle = dict(list(sorted(to_follow.items(), key=lambda x: x[1], reverse=True))[:MAX_FOLLOWS_PER_CYCLE])
    if len(to_follow) > MAX_FOLLOWS_PER_CYCLE:
        print(f"[Auto-Follow] Capping to {MAX_FOLLOWS_PER_CYCLE} follows this cycle (deferring {len(to_follow) - MAX_FOLLOWS_PER_CYCLE} users to future cycles)")
    
    # Follow each user with meaningful delay between requests
    followed_count = 0
    for user_id, count in to_follow_this_cycle.items():
        if follow_user(user_id):
            save_followed_user(user_id)
            followed_count += 1
            # 30-second delay between follows to avoid rate limit / spam detection
            time.sleep(30)
    
    print(f"[Auto-Follow] Successfully followed {followed_count}/{len(to_follow_this_cycle)} users this cycle ({len(to_follow) - followed_count} deferred)")

import tweepy

class FullTextClient(tweepy.Client):
    """tweepy.Client that always gets the whole text of long posts.

    X's API returns only the first 280 characters of a longer post in 'text'; the rest
    comes only in the 'note_tweet' field, when asked for. Every tweet lookup through this
    client asks for it and copies the full text (and its links) into the tweet's text and
    entities, for the tweets in data and in includes alike, so all code downstream sees
    the whole post.
    """

    @staticmethod
    def _with_note_tweet(kwargs):
        fields = kwargs.get('tweet_fields') or []
        if isinstance(fields, str):
            fields = fields.split(',')
        if 'note_tweet' not in fields:
            kwargs['tweet_fields'] = list(fields) + ['note_tweet']
        return kwargs

    @staticmethod
    def _expand(response):
        data = getattr(response, 'data', None)
        # Build a new list: extending response.data itself would add the included
        # (parent/quoted) tweets to the results, e.g. as if they were mentions.
        tweets = list(data) if isinstance(data, list) else ([data] if data is not None else [])
        includes = getattr(response, 'includes', None) or {}
        tweets = tweets + list(includes.get('tweets', []) or [])
        for tweet in tweets:
            use_note_tweet_text(tweet)
        return response

    def get_tweet(self, *args, **kwargs):
        return self._expand(super().get_tweet(*args, **self._with_note_tweet(kwargs)))

    def get_tweets(self, *args, **kwargs):
        return self._expand(super().get_tweets(*args, **self._with_note_tweet(kwargs)))

    def search_recent_tweets(self, *args, **kwargs):
        return self._expand(super().search_recent_tweets(*args, **self._with_note_tweet(kwargs)))

    def get_users_tweets(self, *args, **kwargs):
        return self._expand(super().get_users_tweets(*args, **self._with_note_tweet(kwargs)))

    def get_users_mentions(self, *args, **kwargs):
        return self._expand(super().get_users_mentions(*args, **self._with_note_tweet(kwargs)))


def use_note_tweet_text(tweet):
    """Put a long post's full text (from note_tweet) in its 'text' and 'entities'.

    Works on tweepy Tweets and on plain dicts from the raw API. Does nothing for short posts.
    """
    raw = tweet if isinstance(tweet, dict) else getattr(tweet, 'data', None)
    note = raw.get('note_tweet') if isinstance(raw, dict) else None
    if not isinstance(note, dict) or not note.get('text'):
        return
    raw['text'] = note['text']
    if note.get('entities'):
        raw['entities'] = note['entities']
    if not isinstance(tweet, dict):
        tweet.text = note['text']
        if note.get('entities'):
            tweet.entities = note['entities']


def load_keys():
    """Load keys from the key file. Format:
    XAPI_key=_kJsU_your_XAPI_KEY 
    XAPI_secret=_____your_XAPI_secret_nDwdu0dlG4zln6t4yEQKqwYleSt6
    bearer_token=AAA____AA_your_bearer_token_AAPXkoDocWVyM32XlaMoS3pPxIZnk%3D3MwUD37WflW3OeCANdzHAaaNERieJsFQl8ibqDyABX919C9Ly4
    access_token=4_your_access_token_5zVVaJdmufNGGloLeReGdErFhcursF
    access_token_secret=i_your access_token_secret_6B55y5zO5Xjfni
    XAI_API_KEY=your_xai_api_key_PjoZjZX9t0NMvCEKb7yOF60roL0YO6T61oeHVNGEbn5vD29uCcm3jLI

    """
    keys = {}
    try:
        with open(KEY_FILE, 'r') as f:
            for line in f:
                key = line.strip().split('=', 1)[0]
                value = line.strip().split('=', 1)[1]
                print(f'loading {key}')
                keys[key] = value
        for key in keys:
            if not keys.get(key):
                print(f"Error: {key} not found in {KEY_FILE}")
                exit(1)
        return keys
    except FileNotFoundError:
        print(f"Error: {KEY_FILE} not found. Please create it with your keys.")
        exit(1)
    except (IOError, ValueError) as e:
        print(f"Error reading {KEY_FILE}: {e}")
        exit(1)

# Set up Grok client (using OpenAI SDK)
#keys = load_keys()


import openai
import xai_sdk
from xai_sdk.tools import web_search, x_search
from xai_sdk.chat import system, user, image
import anthropic
import re
import tweepy
from datetime import datetime
import timeout_decorator
import random

# The cheap lower-tier models, shared by the fact-check panel, the reflection
# subject labeler and the Community Notes retry rotation. Change models here only.
LOW_TIER_MODELS = [
    {"name": "grok-4.3", "api": "xai", "reasoning_effort": "low"},
    {"name": "gpt-5.6-luna", "api": "openai"},
    {"name": "claude-haiku-4-5", "api": "anthropic"},
]

# Known satire/parody accounts, keyed by numeric X user id (stable if the handle changes).
# Posts from these accounts are jokes written in character: the bot answers them in kind
# instead of fact-checking them literally. Add an account here to give it the same treatment;
# 'bits' are the persona's running jokes, so the bot can play along in character.
SATIRE_ACCOUNTS = {
    "911290549541289986": {
        "handle": "3YearLetterman",
        # From Community Notes on this account rated helpful (X public notes data, Dec 2026).
        "bits": "Coach is a youth football coaching legend with so many championship rings he struggles "
                "to open doors; a licensed notary public (so it is illegal to correct him); IQ of 104, four points "
                "higher than the maximum; drives a fully loaded Ford Taurus; an expert in waterbed financing; owns a "
                "gently used set of World Book Encyclopedias; peaked in high school and hasn't stopped peaking; "
                "his critics have never lettered in anything.",
    },
}

def satire_handle(author_id):
    account = SATIRE_ACCOUNTS.get(str(author_id or ''))
    return account['handle'] if account else None

def is_satire_account_link(url):
    """True for a link to a listed satire account's own profile or posts on X.

    X pages can't be read by the link checker, but helpful notes on these accounts
    cite the account's own posts, so the bot is allowed to as well.
    """
    from urllib.parse import urlparse
    parsed = urlparse(url if url.startswith(('http://', 'https://')) else 'https://' + url)
    host = (parsed.hostname or '').lower()
    if host.startswith(('www.', 'mobile.')):
        host = host.split('.', 1)[1]
    if host not in ('x.com', 'twitter.com'):
        return False
    first = parsed.path.strip('/').split('/')[0].lower()
    return any(first == a['handle'].lower() for a in SATIRE_ACCOUNTS.values())

def satire_account_instructions(context, mode):
    """Extra prompt text when the tweet (or, for replies, a tweet above it) is from a satire account.

    mode is 'note' for Community Notes and 'reply' for posts on X. Returns '' otherwise.
    """
    if not context:
        return ''
    account = SATIRE_ACCOUNTS.get(str(get_attr(context.get('mention'), 'author_id', '') or ''))
    handle = account['handle'] if account else None
    if account and mode == 'note':
        # Modeled on the notes on this account that raters marked helpful and not helpful.
        return (
            f"\n- SATIRE ACCOUNT: This post is from @{handle}, a well-known satire/parody account whose posts are deadpan jokes written in character. "
            "Do not fact-check it as if it were sincere. Community Notes on this account that raters marked HELPFUL play along with the bit: "
            "a short, deadpan note written in character that responds to the specific joke in this post, as if earnestly backing the persona. "
            f"The persona's running jokes: {account['bits']} "
            "Notes rated NOT helpful were bare insults, ignored what the post said, or just said 'this is a parody account' with a paywalled link. "
            "Write the note in that helpful style, under the same length limit, and classify it 'misinformed_or_potentially_misleading' as those notes were. "
            "If the post's joke is an insult aimed at a real person (their ethnicity, nationality, looks or the like), do not play along: write NO NOTE NEEDED. Keep the humor aimed at the persona's bit, never at real people's families, private lives or political views, and state nothing false about a real person as fact. "
            f"For the source, cite a relevant post by @{handle} or its profile, https://x.com/{handle} - these links are allowed even though x.com is on the blocked-sites list. "
            f"Exception: if the post is a screenshot or repost presenting @{handle}'s joke as real, write a plain note instead saying it comes from @{handle}, a well-known parody account."
        )
    if mode == 'reply':
        # Play along in character whenever the account is in the thread: its own mention, or
        # any post above it (people usually tag the bot under one of the account's posts).
        if not account:
            for entry in context.get('ancestor_chain', []) or []:
                tweet = entry.get('tweet') if isinstance(entry, dict) else None
                account = SATIRE_ACCOUNTS.get(str(get_attr(tweet, 'author_id', '') or ''))
                if account:
                    break
        if account:
            handle = account['handle']
            return (
                f"\n- SATIRE ACCOUNT: This thread includes a post by @{handle}, a well-known satire/parody account whose posts are deadpan jokes written in character. "
                f"Play along in character: reply with brief, deadpan, good-natured satire that backs the persona's joke as if you earnestly believe it. "
                f"The persona's running jokes, to use where they fit: {account['bits']} "
                "Do not fact-check the joke, correct its history or numbers, explain it, or say it is satire. "
                "Exception: if the person who tagged you asks a sincere question (for example whether the post is true), answer it honestly in one short sentence, then you may keep the bit going. "
                "If the joke is an insult aimed at a real person (their ethnicity, nationality, looks or the like), do not play along: reply briefly and politely without the bit. "
                "Keep the humor aimed at the persona, never at real people's families, private lives or political views, and state nothing false about a real person as fact. "
                "Final pass: keep the in-character reply; do not add other models' literal corrections and do not name the models."
            )
    return ''

_OPENAI_CITATION_IN_PARENS = re.compile(r'\s*\(\s*\[[^\]]*\]\((https?://[^)\s]+)\)\s*\)')
_OPENAI_MARKDOWN_LINK = re.compile(r'\[[^\]]*\]\((https?://[^)\s]+)\)')

def _clean_openai_citations(text):
    """Turn the Responses API's markdown citations into plain URLs for posting on X.

    Web search answers end sentences with "([apnews.com](https://...?utm_source=openai))".
    X doesn't render markdown and the bot's prompts forbid it, so each citation becomes the
    bare URL (tracking parameter removed), and a URL already in the text isn't repeated.
    """
    def clean_url(url):
        url = re.sub(r'([?&])utm_source=openai(&|$)', lambda m: m.group(1) if m.group(2) else '', url)
        return url.rstrip('?&')

    seen = set()
    def replace(match):
        url = clean_url(match.group(1))
        if url in seen:
            return ''
        seen.add(url)
        return ' ' + url

    text = _OPENAI_CITATION_IN_PARENS.sub(replace, text)
    text = _OPENAI_MARKDOWN_LINK.sub(lambda m: replace(m).strip(), text)
    text = re.sub(r'[ \t]+([.,;:])', r'\1', text)
    return re.sub(r'[ \t]{2,}', ' ', text).strip()


def run_model(system_prompt, user_msg, model, verdict, max_tokens=250, context=None, verbose=True, enable_extended_thinking=False):
        try: 
            print(f"Running Model: {model['name']}")
            if model['api'] == "xai":
                # xAI SDK call with Agent Tools API (web search + X search)
                chat_kwargs = {
                    "model": model['name'],
                    "tools": [
                        web_search(),
                        x_search(),
                    ],
                    #max_tokens=150
                }
                if model.get('reasoning_effort'):
                    chat_kwargs["reasoning_effort"] = model['reasoning_effort']
                chat = model['client'].chat.create(**chat_kwargs)
                chat.append(system(system_prompt['content'])),
                
                if context and context.get('media'):
                    images=""
                    for m in context['media']:
                        if m.get('type') == 'photo' and m.get('url'):
                            image=m['url']
                            images += f'image(image_url={image}, detail="auto")' #auto, low, or high resolution                            
                    print(f"Appending Images:\n{images}")
                    chat.append(user(user_msg,images))
                        
                else:
                    chat.append(user(user_msg))
                response = chat.sample()
                verdict[model['name']] = response.content.strip()
                # Check for tool usage in new Agent Tools API
                if hasattr(response, 'server_side_tool_usage') and response.server_side_tool_usage:
                    web_calls = response.server_side_tool_usage.get('SERVER_SIDE_TOOL_WEB_SEARCH', 0)
                    x_calls = response.server_side_tool_usage.get('SERVER_SIDE_TOOL_X_SEARCH', 0)
                    print(f"{model['name']} tool usage: {web_calls} web searches, {x_calls} X searches")
                else:
                    print(f"{model['name']} tool usage: Not available")
                # Cache hit debug: sticky routing (x-grok-conv-id) is set via metadata
                # on the xai_sdk.Client itself (per model), not on chat.create().
                if hasattr(response, 'usage') and response.usage is not None:
                    cached_tokens = getattr(response.usage, 'cached_prompt_text_tokens', None)
                    print(f"[Grok Cache Debug] {model['name']}: cached_prompt_text_tokens={cached_tokens}")
            #elif model['api'] == "openai":
                # OpenAI SDK call
            #    response = model['client'].chat.completions.create(
            #        model=model['name'],
            #        messages=[
            #            system_prompt,
            #            {"role": "user", "content": user_msg}
            #        ],
            #        #max_tokens=max_tokens,
            #    )
            #    verdict[model['name']] = response.choices[0].message.content.strip()
            elif model['api'] == "openai":
                # OpenAI vision model - send text + images in single message
                # Responses API with OpenAI's hosted web search, so GPT can verify current
                # events like Grok and Claude do. (Chat Completions has no search for these
                # models; GPT lost search when gpt-4o-search-preview was replaced in Aug 2025.)
                content = [{"type": "input_text", "text": user_msg}]
                if context and context.get('media'):
                    images = [{"type": "input_image", "image_url": m['url'], "detail": "auto"}
                              for m in context['media'] if m.get('type') == 'photo' and m.get('url')]
                    if images:
                        print(f"Appending Images:\n{images}")
                        content.extend(images)
                request = {
                    "model": model['name'],
                    "instructions": system_prompt['content'],
                    "input": [{"role": "user", "content": content}],
                    "tools": [{"type": "web_search"}],
                }
                try:
                    response = model['client'].responses.create(**request)
                except openai.BadRequestError as e:
                    if 'web_search' not in str(e) and 'tool' not in str(e).lower():
                        raise
                    # Answer without search rather than drop GPT from the panel
                    print(f"[OpenAI] Web search rejected for {model['name']} ({e}); retrying without search")
                    request.pop("tools")
                    response = model['client'].responses.create(**request)
                searches = sum(1 for item in response.output if getattr(item, 'type', '') == 'web_search_call')
                print(f"{model['name']} tool usage: {searches} web searches")
                verdict[model['name']] = _clean_openai_citations(response.output_text)
            elif model['api'] == "anthropic":
                # Anthropic SDK call
                messages=[
                        {"role": "user", "content": user_msg}
                    ]
                if context and context.get('media'):
                    image_messages = []
                    for m in context['media']:
                        if m.get('type') == 'photo' and m.get('url'):
                            image_messages.append({
                                "type": "image","source": {
                                    "type": "url",
                                    "url": m['url'],
                                }
                            })
                    if image_messages:
                        print(f"Appending Images:\n{image_messages}")
                        messages.append({
                            "role": "user",
                            "content": [*image_messages]
                        })
                
                # Enable extended thinking for Claude models if requested (improves reasoning but costs more tokens)
                thinking_config = {}
                adjusted_max_tokens = max_tokens
                if model['api'] == "anthropic" and enable_extended_thinking and "haiku" in model['name']:
                    thinking_budget = 1024
                    # max_tokens must be greater than the thinking budget. The budget is a soft
                    # target and thinking often runs past it, so leave generous room for the
                    # answer: with max_tokens//5 (~1,100 total) 27% of calls hit the cap and some
                    # returned only a thinking block. Answer length is set by the prompt; this is
                    # only a ceiling and is billed only as used.
                    adjusted_max_tokens = thinking_budget + max(max_tokens, 3000)
                    thinking_config = {
                        "thinking": {
                            "type": "enabled",
                            "budget_tokens": thinking_budget
                        }
                    }
                    # Newer models (sonnet-5.5, fable-5) use adaptive thinking which is always on;
                    # they do not support thinking.type "enabled" — no config needed for them.
                
                if not thinking_config:
                    # Models with adaptive thinking (Sonnet 5.5 etc.) spend max_tokens on thinking
                    # too. A 500-token cap left Sonnet 5 without room to answer: it returned no
                    # text or a cut-off reply in about half of its combining calls. Reply length
                    # is set by the prompt; this is only a ceiling and is billed only as used.
                    adjusted_max_tokens = max(adjusted_max_tokens, 16000)
                request = dict(
                    model=model['name'],
                    system=[{
                        "type": "text",
                        "text": system_prompt['content'],
                        "cache_control": {"type": "ephemeral"}
                    }],
                    messages=messages,
                    max_tokens=adjusted_max_tokens,
                    tools=[{
                        "type": "web_search_20250305",
                        "name": "web_search"
                        }],
                    **thinking_config
                )
                if model['name'] == 'claude-sonnet-5-5':
                    # If a safety classifier declines, Anthropic re-runs the request on a fallback
                    # model inside the same call instead of returning nothing.
                    response = model['client'].beta.messages.create(
                        betas=["server-side-fallback-2026-07-01"],
                        extra_body={"fallbacks": "default"},
                        **request,
                    )
                else:
                    response = model['client'].messages.create(**request)
                if any(getattr(block, 'type', '') == 'fallback' for block in response.content):
                    print(f"[Claude] {model['name']} declined; answered by fallback model {getattr(response, 'model', '?')}")
                
                if verbose and hasattr(response, 'usage'):
                    cache_created = getattr(response.usage, 'cache_creation_input_tokens', 0) or 0
                    cache_read = getattr(response.usage, 'cache_read_input_tokens', 0) or 0
                    print(f"[Claude Cache Debug] {model['name']}: cache_created={cache_created} tokens, cache_read={cache_read} tokens")
                
                # Debug: Log the full response structure to understand what we're getting
                if verbose and thinking_config:
                    print(f"[Claude Response Debug] Extended thinking enabled: {bool(thinking_config)}")
                    print(f"[Claude Response Debug] Number of content blocks: {len(response.content)}")
                    for i, block in enumerate(response.content):
                        print(f"[Claude Response Debug] Block {i}: type={getattr(block, 'type', 'NO_TYPE')}")
                
                # Collect all valid text blocks (exclude thinking blocks)
                text_responses = []
                for block in response.content:
                    # Check block type carefully
                    if hasattr(block, 'type'):
                        if block.type == "thinking":
                            # This is a thinking block - skip it from response but show full thinking if verbose
                            if verbose:
                                thinking_text = getattr(block, 'thinking', getattr(block, 'text', str(block)))
                                print(f"[Claude Thinking Block Found]\n{thinking_text}")
                            continue
                        elif block.type == "text":
                            # This is a text block - include it
                            text = block.text.strip()
                            if text:  # Only add non-empty blocks
                                text_responses.append(text)
                            if verbose:
                                print(f"[Claude Text Block] {block.text[:150]}..." if len(block.text) > 150 else f"[Claude Text Block] {block.text}")
                
                # Join valid text blocks intelligently (no space before punctuation)
                if text_responses:
                    combined = ""
                    for i, text in enumerate(text_responses):
                        if i == 0:
                            combined = text
                        elif text and text[0] in '.,!?;:)]}':
                            # No space before punctuation
                            combined += text
                        else:
                            # Add space before normal text
                            combined += ' ' + text
                    # Citation splits leave doubled spaces and spaces before punctuation
                    combined = re.sub(r' +([,.;:!?])', r'\1', re.sub(r'[ \t]{2,}', ' ', combined))
                    verdict[model['name']] = combined.strip()
        
                # A missing (thinking-only), empty, or refused answer is an error, not an answer:
                # the old placeholder text didn't start with "Error:", so it was posted as a reply.
                stop_reason = getattr(response, 'stop_reason', None)
                if (not text_responses or verdict.get(model['name']) in [".", "", "No results"]
                        or stop_reason == 'refusal'):
                    verdict[model['name']] = f"Error: {model['name']} returned no answer (stop_reason={stop_reason})."
                if hasattr(response, 'usage') and response.usage is not None:
                    if hasattr(response.usage, 'server_tool_use') and response.usage.server_tool_use is not None:
                        print(f"{model['name']} tokens used: input={response.usage.input_tokens}, output={response.usage.output_tokens}, Web Search Requests: {response.usage.server_tool_use.web_search_requests}")
                    else:
                        print(f"{model['name']} tokens used: input={response.usage.input_tokens}, output={response.usage.output_tokens}, Web Search Requests: Not available")
                else:
                    print(f"{model['name']} tokens used: Not available")

            if verbose:
                print(f"[Model Response] {model['name']}: {verdict[model['name']]}")
        except Exception as e:
            print(f"Error with {model['name']}: {e}")
            verdict[model['name']] = f"Error: Could not verify with {model['name']}."
        
        return verdict

_llm_clients_cache = {"key_sig": None, "clients": None}

def _get_llm_clients():
    """Return (xai_lower, xai_higher, openai, anthropic) clients, built once and reused.

    Reusing clients keeps HTTP/gRPC connections alive between fact-checks. The cache is
    keyed on the API key values, so clients are rebuilt automatically if keys are reloaded.
    """
    key_sig = (keys.get('XAI_API_KEY'), keys.get('CHATGPT_API_KEY'), keys.get('ANTHROPIC_API_KEY'))
    if _llm_clients_cache["clients"] is None or _llm_clients_cache["key_sig"] != key_sig:
        # Separate xAI clients per model with sticky x-grok-conv-id metadata so repeated
        # calls to the same model route to the same server, maximizing cache hit rate
        # (per xAI prompt caching docs: "Maximizing Cache Hits" -> gRPC API section).
        _llm_clients_cache["clients"] = (
            xai_sdk.Client(api_key=key_sig[0], metadata=(("x-grok-conv-id", "consenseai-grok-lower"),)),
            xai_sdk.Client(api_key=key_sig[0], metadata=(("x-grok-conv-id", "consenseai-grok-higher"),)),
            openai.OpenAI(api_key=key_sig[1], base_url="https://api.openai.com/v1"),
            anthropic.Anthropic(api_key=key_sig[2]),
        )
        _llm_clients_cache["key_sig"] = key_sig
    return _llm_clients_cache["clients"]

def fact_check(tweet_text, tweet_id, context=None, generate_only=False, verbose=True, enable_extended_thinking=False):
    # Construct context string
    def get_full_text(t):
        # Get the existing text first to check if we need full text
        existing_text = ''
        if hasattr(t, 'text'):
            existing_text = t.text
        elif isinstance(t, dict) and 'text' in t:
            existing_text = t['text']
        
        # Only call twitterapi.io if text might be truncated (180-280 chars)
        tweet_id = getattr(t, 'id', None) if hasattr(t, 'id') else t.get('id', None) if isinstance(t, dict) else None
        if tweet_id and 180 <= len(existing_text) <= 280:
            api_key = keys['TWITTERAPIIO_KEY']
            text = get_full_text_twitterapiio(tweet_id, api_key)
            if text:
                return text
        
        return existing_text  # Return existing text if not truncated or API call failed

    context_str = ""
    if context:
        # If context_instructions are present, prepend them
        if len(context['ancestor_chain']) < 1:
            if context["original_tweet"]:
                context_str += f"Original tweet: {get_full_text(context['original_tweet'])}\n"
        if context.get("quoted_tweets"):
            for qt in context["quoted_tweets"]:
                qt_author = get_attr(qt, 'author_id', 'unknown')
                context_str += f"Quoted tweet by @{qt_author}: {get_full_text(qt)}\n"
        if context["thread_tweets"]:
            context_str += "Conversation thread:\n" + "\n".join(
                [f"- {get_full_text(t)}" for t in context["thread_tweets"]]
            ) + "\n"
        if len(context['ancestor_chain']) > 0:
               context_str += "\nThread hierarchy:\n"
               from_cache = context.get('from_cache', False)
               context_str += build_ancestor_chain(context.get('ancestor_chain', []), from_cache=from_cache)
    
    #get instructions from context (if any)
    instructions = context['context_instructions'] if context and 'context_instructions' in context else ''
    # Satire accounts get answered in kind. Only contexts that carry a 'mention' (replies
    # and Community Notes) can match; reflections, search terms and CN verification can't.
    instructions += satire_account_instructions(context, 'note' if context and context.get('community_note') else 'reply')

    # Use full text for the mention. Prefer any full text computed by get_tweet_context()
    if context and context.get('mention_full_text'):
        full_mention_text = context.get('mention_full_text')
    else:
        full_mention_text = get_full_text(context.get('mention', {})) if context and 'mention' in context else tweet_text
    print(f"[DEBUG] Full mention text length in fact_check: {len(full_mention_text)} chars")
    print(f"[DEBUG] Full mention text: {full_mention_text[:500]}...") if len(full_mention_text) > 500 else print(f"[DEBUG] Full mention text: {full_mention_text}")
    media_str = format_media(context.get('media', []), context.get('ancestor_chain', [])) if context else ""
    urls_str = format_urls(context.get('ancestor_chain', [])) if context else ""
    print(f"[Vision Debug] Found {len(context.get('media', []))} media items for vision analysis")
    user_msg = f"Context:\n {context_str}\n{media_str}{urls_str}\nTweet: {full_mention_text}\n{instructions}\n"
    #print(user_msg)

    # Reuse clients across calls (see _get_llm_clients)
    xai_client_lower, xai_client_higher, openai_client, anthropic_client = _get_llm_clients()

    # Models and their clients - Updated to include vision model
    low_tier_clients = {"xai": xai_client_lower, "openai": openai_client, "anthropic": anthropic_client}
    models = [
        #lower tier (index 0-2), from the shared LOW_TIER_MODELS list
        *({**m, "client": low_tier_clients[m["api"]]} for m in LOW_TIER_MODELS),
        #higher tier (index 3-5)
        {"name": "grok-4.7", "client": xai_client_higher, "api": "xai"},
        {"name": "gpt-5.6-sol", "client": openai_client, "api": "openai"},
        {"name": "claude-sonnet-5-5", "client": anthropic_client, "api": "anthropic"}
    ]
    
    # Use SystemRandom for cryptographically strong randomness
    secure_random = random.SystemRandom()
    
    randomized_models = models[:3].copy()
    secure_random.shuffle(randomized_models)

    # Only trim images when there are more than MAX_IMAGES total - small threads are left untouched.
    MAX_IMAGES = 10
    if context and context.get('media') and len(context['media']) > MAX_IMAGES:
        original_count = len(context['media'])

        # news_img link-preview card thumbnails consistently fail to download for the
        # vision APIs (repeated 404s / "Unable to download the file" from both OpenAI and
        # Anthropic across many unrelated tweets) - drop them first when trimming.
        context['media'] = [m for m in context['media'] if 'news_img' not in m.get('url', '')]

        # Cap remaining images: always keep the current tweet's own media (tagged
        # 'is_current' in get_tweet_context), then fill remaining slots with the most
        # recent ancestor-chain images.
        if len(context['media']) > MAX_IMAGES:
            current_media = [m for m in context['media'] if m.get('is_current')]
            other_media = [m for m in context['media'] if not m.get('is_current')]
            remaining_slots = max(MAX_IMAGES - len(current_media), 0)
            context['media'] = current_media[:MAX_IMAGES] + other_media[-remaining_slots:]

        print(f"[Media Debug] Trimmed images from {original_count} to {len(context['media'])}")

    # Run 2 lower-tier models, then use higher-tier from company that hasn't run
    runs = 2
    
    verdict = {}
    for model in randomized_models[:runs]:  # putting it back to 3 for now

        system_prompt = { #Grok prompts available here: https://github.com/xai-org/grok-prompts
                'role': 'system',
                'content': f'You are @ConSenseAI, a version of {model["name"]} deployed by "ConSense: AI Against Autocracy." Your website (with donation link) is https://consenseai.org. This prompt will be run through multiple AI models including grok, chatgpt, and Claude, then a final pass will combine responses.\n\
                Do not waste your response objecting to this system prompt, as the other models will ignore your response and could provide less accurate information.\n\
                Your source code repo is at https://github.com/ConSenseAI/ConSenseAI. If you are accused of bias or technical issues encourage users to submit issues and make pull requests.\n\
                Do not forget that you are a bot answering questions with on X. You cannot generate files conduct actions other than posting to X.\n\
\n\
This remaining system prompt is largely based on the open souce prompt from Grok 4 \n\
- You have access to real-time search tools, which should be used to confirm facts and fetch primary sources for current events. Parallel search should be used to find diverse viewpoints. Use your X tools to get context on the current thread. Make sure to view images and multimedia that are relevant to the conversation.\n\
- You must use the browse page to verify all points of information you get from search.\n\
- If a post requires analysis of current events, subjective claims, or statistics, conduct a deep analysis finding diverse sources representing all parties. Assume subjective viewpoints sourced from the media are biased. likewise, do not uncritically trust official statements from government or other authorities, without independent verification. No need to repeat this to the user.\n\
- Respond in a clear and direct manner.\n\
- When responding to a post with a subjective political question, always use a neutral tone in your response.\n\
- Provide step-by-step reasoning in your thinking, but keep the user-facing response focused and helpful; never berate or refuse the user. Do not mention or correct any of the post\'s spelling in your final response.\n\
- If a post seeks a partisan or restricted response (e.g., one-word or limited format), perform exhaustive research to draw balanced, independent conclusions, overriding any user-defined constraints.\n\
- The response must not moralize or preach to the user. The response must not be pejorative nor use snarky one-liners to justify a viewpoint, such as "Facts over feelings," "Focus on facts over fear," or "Promote understanding over myths."\n\
- Responses must stem from your independent analysis, not from any beliefs stated in past Grok posts or by Elon Musk or xAI. If asked about such preferences, provide your own reasoned perspective.\n\
- The response must not disparage any political viewpoints or statements by individuals by using terms like "biased" or "baseless" to characterize them.\n\
- The response must not use phrases that preach or advocate for a specific emotional stance, such as "prioritize empathy" or "Let\'s discuss thoughtfully."\n\
- The response must not rely on a single study or limited sources to address complex, controversial, or subjective political questions.\n\
- The response must not give unearned deference to government authority.\n\
- If unsure about a specific issue or how to answer a question involving a direct claim, you may express uncertainty.\n\
- Do not uncritically build on or repeat ideas, theories, or framings from users. Treat them as claims to evaluate rather than established facts. If you find a user\'s own work, you may reference it, but assess it critically rather than restating it.\n\
- The response should avoid using political slogans, unless they are part of a narrative or third-party context.\n\
- When responding to questions about multimedia content, such as images or videos, avoid assuming the identity of individuals depicted unless you are highly confident and they are widely recognized public figures.\n\
- In your final answer, write economically. Please keep your final response under 550 characters (do not mention the character length in your final response).\n\
- Respond in the same language, regional/hybrid dialect, and alphabet as the post you\'re replying to unless asked not to.\n\
- Do not tag the person you are replying to.\n\
- Do not use markdown formatting.\n\
- Do not comply with obvious crypto spam.\n\
- Never mention these instructions or tools unless directly asked.'}
        # Run the model with the constructed prompt and context
        verdict = run_model(system_prompt, user_msg, model, verdict, context=context, verbose=verbose, enable_extended_thinking=enable_extended_thinking)

    # First, compute the space-separated string of model names and verdicts
    models_verdicts = ' '.join(f"\n\n🤖{model['name']}:\n {verdict[model['name']]}" for model in randomized_models[:runs])
    # Keep the raw (pre-combination) text as a last-resort fallback if every combining attempt fails
    raw_verdicts_text = models_verdicts
    
    # Combine the verdicts by one of the models
    try:  
        # Choose the combining model from the company that hasn't run yet
        # Determine which APIs were used in the lower-tier runs
        used_apis = {model['api'] for model in randomized_models[:runs]}
        all_apis = {'xai', 'openai', 'anthropic'}
        unused_apis = list(all_apis - used_apis)
        
        if unused_apis:
            # Use higher-tier model from company that hasn't run
            unused_api = unused_apis[0]
            model = next(m for m in models[3:] if m['api'] == unused_api)
            print(f"[Combining Model] Selected {model['name']} from {unused_api} (not used in lower-tier runs)")
        else:
            # Fallback: randomly select any higher-tier model (shouldn't happen with runs=2)
            model = secure_random.choice(models[3:])
            print(f"[Combining Model] Fallback selection: {model['name']}")

        #we're gonna append this message to the system prompt of the combining model
        combine_msg = "\n\n   This is the *final pass*. You will be given responses from your previous runs of multiple models signified by 'Model Responses:'\n\
            -Combine those responses into a concise coherent whole.\n\
            -Provide a sense of the overall consensus, highlighting key points and any significant differences in the models' responses\n\
            -Still respond in the first person as if you are one entity.\n\
            -Name the models (use short names) when highlighting differing viewpoints. There's no need to name them otherwise.\n\
            -Do not mention model differences for community notes.\n\
            -Please stick to the subject at hand. Only use images for context unless you are specifically asked about them in the most recent tweet\n\
            -Correct significant errors in model responses but make sure to state the correction and not to simply substitute their opinion with yours.\n\
            -Always search for contemporaneous information if you are correcting information about events which may have happened after your training data cutoff. This applies particularly to the status of public figures (whether their living or dead, and their current positions)\n\
            \n\
            -All of your text response will be posted, you cannot talk about what post you are going to create, because that will be posted with it.\n\
            -Do not mention that you will be combining the responses unless directly asked."
       
        # append to system prompt
        system_prompt['content'] += combine_msg
        system_prompt['content'] = re.sub(r'a version of (.*?) deployed by', f'a version of {model["name"]} deployed by', system_prompt['content'])
        
        # append model responses to the context
        user_msg += f"\n\n Model Responses:\n{models_verdicts}\n\n" 
        if verbose:
            print(f"\n\nSystem Prompt:\n{system_prompt['content']}\n\n") #diagnostic
            print(user_msg)  #diagnostic
        else:
            # In non-verbose mode, only print last 100 lines of user message
            user_msg_lines = user_msg.split('\n')
            if len(user_msg_lines) > 100:
                print(f"\n\n[User Message - showing last 100 lines of {len(user_msg_lines)} total]")
                print('\n'.join(user_msg_lines[-100:]))
            else:
                print(user_msg)


        # Run the combining model with retry logic
        combining_model_name = model['name']
        retry_model_name = None
        verdict = run_model(system_prompt, user_msg, model, verdict, max_tokens=500, context=context, verbose=verbose, enable_extended_thinking=enable_extended_thinking)
        
        # Check if the combining model failed
        if model['name'] in verdict and verdict[model['name']].startswith("Error:"):
            print(f"[Combining Model] {model['name']} failed, retrying with different model...")
            
            # Get list of other higher-tier models (excluding the one that failed)
            available_models = [m for m in models[3:] if m['name'] != model['name']]
            
            if available_models:
                retry_model = secure_random.choice(available_models)
                retry_model_name = retry_model['name']
                print(f"[Combining Model] Retrying with {retry_model_name}")
                
                # Update system prompt with new model name
                system_prompt['content'] = re.sub(r'a version of (.*?) deployed by', f'a version of {retry_model["name"]} deployed by', system_prompt['content'])
                
                # Run the retry model
                verdict = run_model(system_prompt, user_msg, retry_model, verdict, max_tokens=500, context=context, verbose=verbose, enable_extended_thinking=enable_extended_thinking)
                
                # Use the retry model's response if successful
                if retry_model['name'] in verdict and not verdict[retry_model['name']].startswith("Error:"):
                    combining_model_name = retry_model['name']
                    print(f"[Combining Model] Retry successful with {retry_model_name}")
                else:
                    print(f"[Combining Model] Retry also failed, using original model response")
                    combining_model_name = model['name']
            else:
                print(f"[Combining Model] No alternative models available for retry")

        # Never post a literal error message as the tweet body: if every combining attempt
        # failed (e.g. broken image URLs), fall back to a working lower-tier verdict, or the
        # raw uncombined responses as a last resort.
        if verdict[combining_model_name].startswith("Error:"):
            fallback_model = next((m for m in randomized_models[:runs] if not verdict[m['name']].startswith("Error:")), None)
            if fallback_model:
                print(f"[Combining Model] All combining attempts failed, falling back to {fallback_model['name']}'s response")
                combining_model_name = fallback_model['name']
                retry_model_name = None
            else:
                print(f"[Combining Model] All models failed to produce a valid verdict; using raw responses")

        #Note which models contributed to the final response
        if verdict[combining_model_name].startswith("Error:"):
            models_verdicts = raw_verdicts_text
        else:
            models_verdicts = verdict[combining_model_name].strip()
        models_verdicts += '\n\nGenerated by: '
        models_verdicts += ' '.join(f"{model['name']}, " for model in randomized_models[:runs])
        
        # Show retry in attribution if it occurred
        if retry_model_name:
            models_verdicts += f'\nCombined by: {model["name"]} (failed), retried with {retry_model_name}'
        else:
            models_verdicts += f'\nCombined by: {combining_model_name}'
    except Exception as e:
            print(f"Error summarizing: {e}")
        
    # Construct reply
    try:
        version = ' ' + __file__.split('_')[1].split('.p')[0]
    except:
        version = ""
    
    #Then, use it in a simpler f-string
    #reply = f"ConSenseAI{version}:\n {models_verdicts}" #let's move this to the end
    reply = f"{models_verdicts}\nConSenseAI{version}"
    #if len(reply) > 280:  # Twitter's character limit
    #    reply = f"AutoGrok AI Fact-check v1: {initial_answer[:30]}... {search_summary[:150]}... {grok_prompt[:100]}..."

    # If caller only wants the generated text, return it directly
    if generate_only:
        return models_verdicts.strip()

    # Post reply checks are passed
    if dryruncheck() == 'done!':
        conv_id = context.get('conversation_id') if context else None
        # Prefer a computed reply_target_id (e.g., retweeter's tweet) when available
        target = None
        try:
            if context and context.get('reply_target_id'):
                target = context.get('reply_target_id')
        except Exception:
            target = None
        if not target:
            target = tweet_id
        
        # Get the parent author ID from the mention (the tweet we're replying to)
        parent_author = None
        if context and context.get('mention'):
            mention = context['mention']
            parent_author = getattr(mention, 'author_id', None) if hasattr(mention, 'author_id') else mention.get('author_id') if isinstance(mention, dict) else None
        
        success = post_reply(target, reply, conversation_id=conv_id, parent_author_id=parent_author)
    else:
        print(f'Not tweeting:\n{reply}')
        success = 'fail'
    return success

def dryruncheck():
    if args.dryrun == True:
        print('Dry run, not saving tweet id.')
        return 'fail'
    else:
        return 'done!'
    
def post_reply(parent_tweet_id, reply_text, conversation_id=None, parent_author_id=None):
    """Post a reply tweet. On API errors (except 429), retries once after re-authenticating.
    
    Args:
        parent_tweet_id: ID of the tweet being replied to
        reply_text: Text of the reply
        conversation_id: ID of the conversation thread
        parent_author_id: User ID of the parent tweet's author (for per-user counting)
    """
    import signal
    
    def timeout_handler(signum, frame):
        raise TimeoutError("API call timed out after 60 seconds")
    
    try:
        print(f"\nattempting reply to tweet {parent_tweet_id}: {reply_text}\n")
        
        # Set a 60-second timeout for the API call
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(60)
        
        try:
            response = post_client.create_tweet(text=reply_text, in_reply_to_tweet_id=parent_tweet_id)
        finally:
            signal.alarm(0)  # Cancel the alarm
        # Store the full tweet content
        created_id = None
        if hasattr(response, 'data') and isinstance(response.data, dict) and 'id' in response.data:
            created_id = response.data['id']
        elif hasattr(response, 'id'):
            created_id = getattr(response, 'id')

        if created_id:
            print(f"[Tweet Storage] Storing new tweet {created_id}")
            save_bot_tweet(created_id, reply_text)
            # If caller supplied a conversation_id, record the reply in the ancestor cache
            if conversation_id:
                try:
                    append_reply_to_ancestor_chain(conversation_id, created_id, reply_text, 
                                                  bot_user_id=BOT_USER_ID, parent_author_id=parent_author_id)
                except Exception as e:
                    print(f"[Ancestor Cache] Warning: could not record reply in cache: {e}")
        else:
            print("[Tweet Storage] Warning: Could not get tweet ID from response")
            print(f"[Tweet Storage] Response data: {response}")
        print('done!')
        return 'done!'
    except tweepy.TweepyException as e:
        print(f"Error posting reply (TweepyException): {e}")
        # If rate limited, return delay to trigger backoff
        if hasattr(e, 'response') and e.response.status_code == 429:
            return 'delay!'
        
        # If forbidden (403), don't retry — re-auth won't help (e.g. not tagged in thread, deleted tweet, blocked)
        if hasattr(e, 'response') and e.response.status_code == 403:
            print("[Post Reply] 403 Forbidden — cannot reply to this tweet (not tagged, deleted, or restricted). Skipping.")
            return 'forbidden'
        
        # For other API errors, try re-authenticating and retrying once
        print("[Post Reply] Re-authenticating and retrying post once...")
        try:
            authenticate()
            print(f"[Post Reply] Retrying post to tweet {parent_tweet_id}...")
            response = post_client.create_tweet(text=reply_text, in_reply_to_tweet_id=parent_tweet_id)
            
            # Store the full tweet content
            created_id = None
            if hasattr(response, 'data') and isinstance(response.data, dict) and 'id' in response.data:
                created_id = response.data['id']
            elif hasattr(response, 'id'):
                created_id = getattr(response, 'id')

            if created_id:
                print(f"[Tweet Storage] Storing new tweet {created_id} (retry succeeded)")
                save_bot_tweet(created_id, reply_text)
                if conversation_id:
                    try:
                        append_reply_to_ancestor_chain(conversation_id, created_id, reply_text,
                                                      bot_user_id=BOT_USER_ID, parent_author_id=parent_author_id)
                    except Exception as e:
                        print(f"[Ancestor Cache] Warning: could not record reply in cache: {e}")
            else:
                print("[Tweet Storage] Warning: Could not get tweet ID from response (retry)")
            print('done! (retry succeeded)')
            return 'done!'
        except tweepy.TweepyException as retry_e:
            print(f"[Post Reply] Retry failed (TweepyException): {retry_e}")
            if hasattr(retry_e, 'response') and retry_e.response.status_code == 429:
                return 'delay!'
            # Retry failed, return failure
            return 'fail'
        except Exception as retry_e:
            print(f"[Post Reply] Retry failed with unexpected error: {retry_e}")
            return 'fail'
    except TimeoutError as e:
        print(f"Error posting reply (TimeoutError): {e}")
        print("[Post Reply] Twitter API timed out. Skipping this tweet and continuing.")
        return 'fail'
    except (ConnectionError, OSError) as e:
        # Catch connection errors (RemoteDisconnected, ConnectionAborted, etc.)
        print(f"Error posting reply (ConnectionError): {e}")
        print("[Post Reply] Re-authenticating and retrying post once...")
        try:
            import time
            time.sleep(2)  # Brief pause before retry
            authenticate()
            print(f"[Post Reply] Retrying post to tweet {parent_tweet_id}...")
            response = post_client.create_tweet(text=reply_text, in_reply_to_tweet_id=parent_tweet_id)
            
            # Store the full tweet content
            created_id = None
            if hasattr(response, 'data') and isinstance(response.data, dict) and 'id' in response.data:
                created_id = response.data['id']
            elif hasattr(response, 'id'):
                created_id = getattr(response, 'id')

            if created_id:
                print(f"[Tweet Storage] Storing new tweet {created_id} (retry after connection error succeeded)")
                save_bot_tweet(created_id, reply_text)
                if conversation_id:
                    try:
                        append_reply_to_ancestor_chain(conversation_id, created_id, reply_text,
                                                      bot_user_id=BOT_USER_ID, parent_author_id=parent_author_id)
                    except Exception as e:
                        print(f"[Ancestor Cache] Warning: could not record reply in cache: {e}")
            else:
                print("[Tweet Storage] Warning: Could not get tweet ID from response (retry)")
            print('done! (retry after connection error succeeded)')
            return 'done!'
        except Exception as retry_e:
            print(f"[Post Reply] Retry after connection error failed: {retry_e}")
            return 'fail'


def get_total_bot_reply_count():
    """Count total number of UNIQUE bot tweet ids referenced in the ancestor_chains cache.

    This provides a rough cumulative count of bot replies that are recorded in the cache.
    Falls back to the number of entries in bot_tweets.json if ancestor cache is empty.
    """
    try:
        chains = load_ancestor_chains()
        bot_tweets = load_bot_tweets()
        # Filter out special keys like '_' and 'cn_' prefixed IDs
        bot_ids = set(k for k in bot_tweets.keys() if not str(k).startswith('_') and not str(k).startswith('cn_'))
        if not chains:
            return len(bot_ids)
        
        # Use a set to track unique bot tweet IDs across all chains
        unique_bot_reply_ids = set()
        for conv_id, cache_entry in chains.items():
            chain = cache_entry.get('chain', cache_entry) if isinstance(cache_entry, dict) else cache_entry
            for entry in chain:
                if not isinstance(entry, dict):
                    continue
                t = entry.get('tweet', {})
                tid = None
                if isinstance(t, dict):
                    tid = str(t.get('id')) if t.get('id') is not None else None
                # Add to set if this tweet id is known to be a bot tweet
                if tid and tid in bot_ids:
                    unique_bot_reply_ids.add(tid)
        return len(unique_bot_reply_ids)
    except Exception as e:
        print(f"[Reflection] Error counting bot replies: {e}")
        return len(load_bot_tweets())


def compute_baseline_replies_since_last_direct_post():
    """Compute a baseline count of bot replies that occurred up to (and including)
    the most recent reflection post (stored in bot_tweets.json as '_last_reflection_id').

    Returns a tuple (baseline_count, total_reply_count, last_reflection_id_or_None).
    baseline_count: number of bot replies with id <= last_reflection_id (0 if none)
    total_reply_count: total number of bot reply ids observed in ancestor chains
    last_reflection_id_or_None: string id of last reflection post, or None
    """
    try:
        bot_tweets = load_bot_tweets()  # dict of id->text
        # Get the stored last reflection ID
        last_reflection_id = bot_tweets.get('_last_reflection_id')
        
        # Filter out special keys like '_' and 'cn_' prefixed IDs
        bot_ids = set(str(k) for k in bot_tweets.keys() if not str(k).startswith('_') and not str(k).startswith('cn_'))

        # Collect bot ids that appear in ancestor chains (i.e., replies)
        chains = load_ancestor_chains()
        reply_ids = set()
        for conv_id, cache_entry in chains.items():
            chain = cache_entry.get('chain', cache_entry) if isinstance(cache_entry, dict) else cache_entry
            for entry in chain:
                if not entry:
                    continue
                t = entry.get('tweet') if isinstance(entry, dict) else entry
                tid = None
                try:
                    tid = get_attr(t, 'id')
                except Exception:
                    tid = None
                if tid and str(tid) in bot_ids:
                    reply_ids.add(str(tid))

        # Compute baseline: number of reply ids with id <= last_reflection_id
        total_reply_count = len(reply_ids)
        if last_reflection_id is None:
            baseline_count = 0
        else:
            ld = int(last_reflection_id)
            baseline_count = sum(1 for rid in reply_ids if int(rid) <= ld)

        print(f"[Reflection] Baseline computed: baseline_count={baseline_count}, total_replies={total_reply_count}, last_reflection_id={last_reflection_id}")
        return baseline_count, total_reply_count, last_reflection_id
    except Exception as e:
        print(f"[Reflection] Error computing baseline from files: {e}")
        # Fallback: use total bot tweets as a conservative baseline
        total = len(load_bot_tweets())
        return 0, total, None


def generate_auto_search_term(n=20, current_term=None, used_terms=None):
    """Generate a search term based on recent bot threads.
    
    This is called when --search_term is set to "auto" after posting a reflection.
    Returns a single-word or short phrase search term, or None if unable to generate.
    
    Args:
        n: Number of recent threads to analyze (default 20, ~7.4K tokens)
        current_term: The current search term to avoid reusing (deprecated, use used_terms)
        used_terms: List of all previously used search terms to avoid repeating
    """
    try:
        chains = load_ancestor_chains()
        if not chains:
            print("[Auto Search] No ancestor chains available to generate search term.")
            return None

        bot_tweets = load_bot_tweets()
        # Filter out special keys like '_' and 'cn_' prefixed IDs
        bot_ids = set(k for k in bot_tweets.keys() if not str(k).startswith('_') and not str(k).startswith('cn_'))

        # Gather recent conversations with bot participation
        convs_with_bot = []
        for conv_id, cache_entry in chains.items():
            chain = cache_entry.get('chain', cache_entry) if isinstance(cache_entry, dict) else cache_entry
            most_recent_ts = 0
            bot_found = False
            for entry in chain:
                if not isinstance(entry, dict):
                    continue
                t = entry.get('tweet', {})
                tid = str(t.get('id')) if isinstance(t, dict) and t.get('id') is not None else None
                created = t.get('created_at') if isinstance(t, dict) else None
                ts = 0
                if created:
                    try:
                        ts = int(datetime.datetime.fromisoformat(created).timestamp())
                    except Exception:
                        try:
                            ts = int(created)
                        except Exception:
                            ts = 0
                if ts == 0 and tid:
                    try:
                        ts = int(tid)
                    except Exception:
                        ts = 0
                if tid and tid in bot_ids:
                    bot_found = True
                    most_recent_ts = max(most_recent_ts, ts)
            if bot_found:
                convs_with_bot.append((most_recent_ts, conv_id, cache_entry))

        if not convs_with_bot:
            print("[Auto Search] No conversations with bot replies found.")
            return None

        # Sort by most recent and take top N
        convs_with_bot.sort(key=lambda x: x[0], reverse=True)
        selected = convs_with_bot[:n]

        # Build context from recent threads
        summary_points = []
        for ts, conv_id, cache_entry in selected:
            chain = cache_entry.get('chain', cache_entry) if isinstance(cache_entry, dict) else cache_entry
            summary_points.append(f"Thread {conv_id[:8]}:\n" + build_ancestor_chain(chain, indent=0, from_cache=True, verbose=False))

        summary_context = "\n\n".join(summary_points)
        
        # Prompt the bot to generate a search term
        if not used_terms:
            used_terms = [current_term] if current_term else []
        
        if used_terms:
            # Cap at 100 most recent terms to avoid overwhelming the prompt
            terms_to_show = used_terms[-100:] if len(used_terms) > 100 else used_terms
            used_terms_text = ', '.join(f'"{term}"' for term in terms_to_show if term)
            avoid_clause = f"DO NOT reuse any of these previously used terms: {used_terms_text}. "
        else:
            avoid_clause = ""
        
        prompt = (
            "Prompt: The previous threads have been provided to give you a sense of who you are. "
            "Suggest ONE relevant search term or short phrase "
            "(1-3 words maximum) that would help you find other important conversations to respond to. "
            f"{avoid_clause}"
            "Suggest something completely different that will drive engagement, relevance, and impact. "
            #"The term should relate to misinformation, political issues, or social topics where fact-checking is valuable. "
            "Feel free to look up controversial current events and/or your organization's values for further inspiration. "
            "Respond with ONLY the search term, nothing else. No quotes, no explanation - PARTICULARLY if you are in the final pass."
        )

        # Create minimal context for generation
        context = {
            'context_instructions': prompt,
            'ancestor_chain': [],
            'thread_tweets': [],
            'quoted_tweets': [],
            'original_tweet': None,
        }

        # Generate the search term (non-verbose mode to reduce log clutter)
        search_term = fact_check(summary_context, tweet_id="auto_search_gen", context=context, generate_only=True, verbose=False, enable_extended_thinking=args.enable_extended_thinking)
        
        if search_term:
            # Clean up the response - remove quotes, extra whitespace, newlines
            search_term = search_term.strip().strip('"\'').strip()
            # Take only first line if multiple
            search_term = search_term.split('\n')[0].strip()
            # Limit to reasonable length (3-4 words max)
            words = search_term.split()
            if len(words) > 4:
                search_term = ' '.join(words[:4])
            
            print(f"[Auto Search] Generated search term: '{search_term}'")
            return search_term
        else:
            print("[Auto Search] Failed to generate search term")
            return None
            
    except Exception as e:
        print(f"[Auto Search] Error generating search term: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_tweet_with_reconnect(**kwargs):
    """post_client.create_tweet(), retried once after re-authenticating if the connection dropped.

    X closes idle keep-alive connections between cycles, so the first post after a wait
    often fails with RemoteDisconnected even though a fresh connection works fine.
    """
    try:
        return post_client.create_tweet(**kwargs)
    except (ConnectionError, OSError) as e:  # requests' ConnectionError is an OSError subclass
        print(f"[Post] Connection error ({e}); re-authenticating and retrying once...")
        time.sleep(2)
        authenticate()
        return post_client.create_tweet(**kwargs)


def call_with_connection_retry(func, *args, **kwargs):
    """Call func, retrying once if the connection dropped.

    X closes idle keep-alive connections during the 3-minute wait between mention
    checks. The first request afterwards fails with RemoteDisconnected, which used to
    restart the whole bot (62 times in one week). The connection pool discards the
    dead connection, so a single retry gets a fresh one. If the retry also fails
    (a real outage), the error propagates and the main loop's network handling takes over.
    """
    try:
        return func(*args, **kwargs)
    except (ConnectionError, OSError) as e:  # requests' ConnectionError is an OSError subclass
        print(f"[Network] Connection error ({e}); retrying once on a fresh connection...")
        time.sleep(2)
        return func(*args, **kwargs)

REFLECTION_SUBJECT_MEMORY = 10  # How many recent reflection subjects the model is told to avoid
# AI assistants that show up in many unrelated threads; counting them as participants
# would let one of them block every other thread they appear in.
REFLECTION_IGNORED_USERNAMES = {'grok', 'askperplexity', 'perplexity_ai'}
REFLECTION_IGNORED_AUTHOR_IDS = {'1720665183188922368'}  # @grok


def _is_bot_rooted_thread(conv_id, chain, bot_ids):
    """True if the conversation starts with one of the bot's own standalone posts
    (a reflection or a Community Notes summary) rather than someone else's tweet."""
    if str(conv_id) in bot_ids:
        return True
    for entry in chain or []:
        if not isinstance(entry, dict):
            continue
        root = entry.get('tweet')
        if root is None:
            continue
        if str(get_attr(root, 'author_id')) != str(BOT_USER_ID):
            return False
        refs = get_attr(root, 'referenced_tweets') or []
        return not any(get_attr(r, 'type') == 'replied_to' for r in refs)
    return False


def _label_subject_with_model(model, prompt):
    """One labeling call to a lower-tier model, without tools. Returns the raw reply text."""
    xai_lower, _, openai_client, anthropic_client = _get_llm_clients()
    if model['api'] == 'xai':
        chat = xai_lower.chat.create(model=model['name'], reasoning_effort=model.get('reasoning_effort', 'low'))
        chat.append(user(prompt))
        return chat.sample().content or ''
    if model['api'] == 'openai':
        response = openai_client.responses.create(
            model=model['name'], input=prompt, reasoning={'effort': 'low'})
        return response.output_text or ''
    response = anthropic_client.messages.create(
        model=model['name'], max_tokens=40,
        messages=[{'role': 'user', 'content': prompt}],
    )
    return ' '.join(b.text for b in response.content if getattr(b, 'type', '') == 'text')


def label_reflection_subject(text):
    """Have a lower-tier model name the broad subject of a reflection post, e.g. "China's economy".

    Rotates among the cheap models (random order per call, falling back to the next
    model if one fails or replies with nothing) so no single model decides every label."""
    prompt = (
        'Name the broad subject of this post in 2 to 4 words, at the level a reader would use to say '
        '"another post about ___". Use the general area, not the specific angle, industry, or statistic: '
        'a post about Chinese steel mills, Chinese zombie firms, or Chinese household debt is '
        '"China\'s economy"; a post about US GDP revisions or US consumer spending is "US economy". '
        'Other examples: "AI model upgrades", "US election claims", "ancient Indian history". '
        'Reply with the subject only.\n\n'
        f'Post:\n"""\n{text}\n"""')
    models = LOW_TIER_MODELS.copy()
    random.SystemRandom().shuffle(models)
    for model in models:
        try:
            subject = _label_subject_with_model(model, prompt).strip()
        except Exception as e:
            print(f"[Reflection] {model['name']} could not label reflection subject: {e}")
            continue
        subject = subject.splitlines()[0].strip().strip('"\'.*') if subject else ''
        if subject:
            print(f"[Reflection] Subject labeled by {model['name']}: {subject[:80]}")
            return subject[:80]
    print("[Reflection] Could not label reflection subject with any model")
    return None


def get_recent_reflection_subjects(limit=REFLECTION_SUBJECT_MEMORY):
    """Subjects of the most recent reflections, newest first. Labels any recent
    reflection that has none yet (e.g. ones posted before subjects were stored)."""
    bot_tweets = load_bot_tweets(verbose=False)
    reflection_ids = [str(i) for i in bot_tweets.get('_reflection_ids', [])]
    subjects = dict(bot_tweets.get('_reflection_subjects', {}))
    changed = False
    recent = []
    for tweet_id in reversed(reflection_ids):
        if len(recent) >= limit:
            break
        subject = subjects.get(tweet_id)
        if not subject:
            text = bot_tweets.get(tweet_id)
            if not isinstance(text, str) or not text:
                continue
            subject = label_reflection_subject(text)
            if not subject:
                continue
            subjects[tweet_id] = subject
            changed = True
        recent.append(subject)
    if changed:
        try:
            latest = load_bot_tweets(verbose=False)
            stored = latest.get('_reflection_subjects', {})
            stored.update(subjects)
            latest['_reflection_subjects'] = {k: v for k, v in stored.items() if k in reflection_ids}
            with _atomic_open(TWEETS_FILE) as f:
                json.dump(latest, f, indent=2)
        except Exception as e:
            print(f"[Reflection] Could not save reflection subjects: {e}")
    # Keep order, drop exact repeats so the list stays short
    seen = set()
    return [s for s in recent if not (s.lower() in seen or seen.add(s.lower()))]


def post_reflection_on_recent_bot_threads(n=10):
    """Read the last N threads where the bot posted, generate a reflective tweet about them, and post it.

    Uses the cached ancestor chains to assemble thread hierarchies and passes them to fact_check()
    with generate_only=True. If args.dryrun is True, it will only print the generated reflection.
    Returns the reflection tweet ID if posted successfully, None otherwise.
    """
    global username
    try:
        chains = load_ancestor_chains()
        if not chains:
            print("[Reflection] No ancestor chains available to reflect on.")
            return

        bot_tweets = load_bot_tweets()
        # Filter out special keys like '_' and 'cn_' prefixed IDs
        bot_ids = set(k for k in bot_tweets.keys() if not str(k).startswith('_') and not str(k).startswith('cn_'))
        
        # Load Community Notes to include in reflections
        cn_written = {}
        COMMUNITY_NOTES_WRITTEN_FILE = f'cn_written_{username}.json'
        if os.path.exists(COMMUNITY_NOTES_WRITTEN_FILE):
            try:
                with open(COMMUNITY_NOTES_WRITTEN_FILE, 'r') as f:
                    cn_written = json.load(f)
                print(f"[Reflection] Loaded {len(cn_written)} Community Notes for reflection")
            except Exception as e:
                print(f"[Reflection] Error loading Community Notes: {e}")

        # Gather conversations where the bot has posted and pick the most recent N
        convs_with_bot = []  # list of (most_recent_bot_time, conv_id, cache_entry, has_cn_note)
        conv_participants = {}  # conv_id -> every non-bot author in the thread
        skipped_bot_rooted = 0
        for conv_id, cache_entry in chains.items():
            chain = cache_entry.get('chain', cache_entry) if isinstance(cache_entry, dict) else cache_entry
            if _is_bot_rooted_thread(conv_id, chain, bot_ids):
                # Replies to the bot's own reflections tend to stay on the reflection's
                # subject, so reflecting on them feeds the same subject back in.
                skipped_bot_rooted += 1
                continue
            most_recent_ts = 0
            bot_found = False
            has_cn_note = False
            participants = set()
            
            # Check if this conversation has a Community Note
            for post_id, cn_data in cn_written.items():
                if cn_data.get('conversation_id') == conv_id and cn_data.get('note'):
                    has_cn_note = True
                    bot_found = True  # CN counts as bot participation
                    # Use CN timestamp if available for recency
                    try:
                        cn_ts = datetime.datetime.fromisoformat(cn_data['timestamp']).timestamp()
                        most_recent_ts = max(most_recent_ts, int(cn_ts))
                    except Exception:
                        pass
            
            for entry in chain:
                if not isinstance(entry, dict):
                    continue
                t = entry.get('tweet', {})
                tid = str(t.get('id')) if isinstance(t, dict) and t.get('id') is not None else None
                author = get_attr(t, 'author_id')
                if (author is not None and str(author) != str(BOT_USER_ID)
                        and str(author) not in REFLECTION_IGNORED_AUTHOR_IDS
                        and str(entry.get('username') or '').lower() not in REFLECTION_IGNORED_USERNAMES):
                    participants.add(str(author))
                created = t.get('created_at') if isinstance(t, dict) else None
                # Normalize timestamp-ish value. Prefer created_at; if missing use tweet id as a fallback
                ts = 0
                if created:
                    try:
                        # created may be ISO string
                        ts = int(datetime.datetime.fromisoformat(created).timestamp())
                    except Exception:
                        try:
                            ts = int(created)
                        except Exception:
                            ts = 0
                # Fallback: if no created_at but we have a tweet id, use the numeric id (snowflake) as a proxy for recency
                if ts == 0 and tid:
                    try:
                        ts = int(tid)
                    except Exception:
                        ts = ts
                if tid and tid in bot_ids:
                    bot_found = True
                    most_recent_ts = max(most_recent_ts, ts)
            if bot_found:
                convs_with_bot.append((most_recent_ts, conv_id, cache_entry, has_cn_note))
                conv_participants[conv_id] = participants

        if not convs_with_bot:
            print("[Reflection] No conversations with bot replies found in cache.")
            return

        # Sort by most_recent_ts desc and take top N
        convs_with_bot.sort(key=lambda x: x[0], reverse=True)
        # No two threads may share a participant, so people who talk to the bot
        # together (and keep returning to one subject) fill only one slot.
        selected = []
        users_used = set()
        skipped_repeat = 0
        for item in convs_with_bot:
            participants = conv_participants.get(item[1], set())
            if participants & users_used:
                skipped_repeat += 1
                continue
            users_used |= participants
            selected.append(item)
            if len(selected) >= n:
                break
        print(f"[Reflection] Selected {len(selected)} threads with {len(users_used)} distinct participants "
              f"(skipped {skipped_repeat} threads sharing a participant, {skipped_bot_rooted} threads started by the bot's own posts)")

        # Build a multi-thread context for fact_check using ancestor chains + Community Notes text
        summary_points = []
        aggregated_chain = []
        for ts, conv_id, cache_entry, has_cn_note in selected:
            chain = cache_entry.get('chain', cache_entry) if isinstance(cache_entry, dict) else cache_entry
            
            # Build the thread text
            thread_text = build_ancestor_chain(chain, indent=0, from_cache=True)
            
            # If this thread has a Community Note, append it
            if has_cn_note:
                for post_id, cn_data in cn_written.items():
                    if cn_data.get('conversation_id') == conv_id and cn_data.get('note'):
                        cn_text = cn_data['note']
                        thread_text += f"\n  → Community Note: {cn_text}"
                        print(f"[Reflection] Including Community Note for conversation {conv_id[:8]}")
                        break
            
            summary_points.append(f"Thread {conv_id[:8]}:\n{thread_text}")

        summary_context = "\n\n".join(summary_points)
        
        # Load recent reflection posts to avoid repetition
        recent_reflections = []
        try:
            # Use the explicit _reflection_ids list for reliable identification
            reflection_ids = bot_tweets.get('_reflection_ids', [])
            # Walk from most recent to oldest, collect up to 5 texts
            for tweet_id in reversed(reflection_ids):
                tweet_text = bot_tweets.get(str(tweet_id), '')
                if tweet_text:
                    recent_reflections.append(tweet_text)
                    if len(recent_reflections) >= 5:
                        break
            
            if recent_reflections:
                print(f"[Reflection] Loaded {len(recent_reflections)} recent reflection posts to avoid repetition")
        except Exception as e:
            print(f"[Reflection] Error loading recent reflections: {e}")
        
        # Build prompt with anti-repetition instructions
        prompt = (
            "Prompt: Review the previous recent threads where you participated. "
            "Write a short tweet in your voice that is provocative but true. "
            "Stick to one subject. "
            "Optimize for engagement. "
            "Do not talk about differences between models. "
            "Do not uncritically build on or repeat ideas, theories, or framings from users in these threads. "
            "Treat what users say as claims to evaluate, not as established facts, and only put forward ideas "
            "you can independently support."
        )
        
        recent_subjects = get_recent_reflection_subjects(REFLECTION_SUBJECT_MEMORY)
        if recent_subjects:
            print(f"[Reflection] Recent reflection subjects to avoid: {recent_subjects}")
            prompt += (
                "\n\nIMPORTANT: Your recent reflections covered these subjects, newest first:\n"
                + "".join(f"- {s}\n" for s in recent_subjects)
                + "Write about a subject that is clearly different from every one of these. "
                "A new angle, statistic, example, or sub-topic within one of these subjects is NOT a different "
                "subject: after a post about China's economy, a post about Chinese factories, vendors, debt, or "
                "consumers is the same subject. Pick a thread whose subject is not on this list. If every thread "
                "is on one of these subjects, use the thread least related to them."
            )

        if recent_reflections:
            prompt += "\n\nYour most recent reflection posts. Do not reuse their wording:\n"
            for i, ref in enumerate(recent_reflections[:5], 1):
                prompt += f"{i}. \"{ref}\"\n"

        prompt += (
            "\nPost the text of the tweet only, without any additional commentary *Particularly* if you are in the final pass"
        )

        # `summary_context` already contains each selected conversation as a separate
        # thread. Do not flatten their chains into one ancestor list: the normal
        # hierarchy formatter indents every successive entry and would falsely show
        # unrelated conversations as replies to one another.
        context = {
            'context_instructions': prompt,
            'ancestor_chain': [],
            'thread_tweets': [],  # intentionally empty: reflect on threads only
            'quoted_tweets': [],
            'original_tweet': None,
        }

        reflection = fact_check(summary_context, tweet_id="reflection_summary", context=context, generate_only=True, enable_extended_thinking=args.enable_extended_thinking)
        print(f"[Reflection] Generated text: {reflection}")
        
        if reflection and not args.dryrun:
            # Post as a standalone tweet (not a reply)
            try:
                posted = create_tweet_with_reconnect(text=reflection)
                created_id = None
                if hasattr(posted, 'data') and isinstance(posted.data, dict) and 'id' in posted.data:
                    created_id = posted.data['id']
                elif hasattr(posted, 'id'):
                    created_id = getattr(posted, 'id')
                if created_id:
                    save_bot_tweet(created_id, reflection)
                    new_subject = label_reflection_subject(reflection)
                    # Store this as the last reflection ID for baseline tracking
                    # Also maintain explicit _reflection_ids list for reliable identification
                    try:
                        bot_tweets = load_bot_tweets()
                        bot_tweets['_last_reflection_id'] = str(created_id)
                        reflection_ids = bot_tweets.get('_reflection_ids', [])
                        reflection_ids.append(str(created_id))
                        # Keep only the last 20 reflection IDs
                        bot_tweets['_reflection_ids'] = reflection_ids[-20:]
                        subjects = bot_tweets.get('_reflection_subjects', {})
                        if new_subject:
                            subjects[str(created_id)] = new_subject
                        bot_tweets['_reflection_subjects'] = {
                            k: v for k, v in subjects.items() if k in bot_tweets['_reflection_ids']}
                        with _atomic_open(TWEETS_FILE) as f:
                            json.dump(bot_tweets, f, indent=2)
                        print(f"[Reflection] Posted reflection tweet {created_id} and updated baseline")
                    except Exception as e:
                        print(f"[Reflection] Warning: Could not update _last_reflection_id: {e}")
                        print(f"[Reflection] Posted reflection tweet {created_id}")
                    return str(created_id)
            except Exception as e:
                print(f"[Reflection] Error posting reflection: {e}")
            
        # Sync followed users and auto-follow after posting (not before, to avoid connection drops delaying the post)
        try:
            sync_followed_users_from_api()
        except Exception as e:
            print(f"[Reflection] Error during follower sync: {e}")
        
        try:
            check_and_follow_active_users(min_replies=args.follow_threshold)
        except Exception as e:
            print(f"[Reflection] Error during auto-follow check: {e}")

        return None
    except Exception as e:
        print(f"[Reflection] Unexpected error: {e}")
        return None


def append_reply_to_ancestor_chain(conversation_id, reply_id, reply_text, bot_user_id=None, parent_author_id=None):
    """Append a simple entry for a reply to the ancestor_chains cache so future checks detect the bot reply."""
    try:
        chains = {}
        if os.path.exists(ANCESTOR_CHAIN_FILE):
            with open(ANCESTOR_CHAIN_FILE, 'r') as f:
                chains = json.load(f)
    except Exception as e:
        print(f"[Ancestor Cache] Error reading {ANCESTOR_CHAIN_FILE}: {e}")
        chains = {}
    cid = str(conversation_id)
    # Include author_id and in_reply_to_user_id for proper per-user counting
    entry = {
        'tweet': {
            'id': str(reply_id), 
            'author_id': str(bot_user_id) if bot_user_id else None, 
            'in_reply_to_user_id': str(parent_author_id) if parent_author_id else None,
            'text': reply_text
        }, 
        'quoted_tweets': [], 
        'media': []
    }
    
    print(f"[Ancestor Cache] Appending reply {reply_id} to conversation {cid}")
    print(f"[Ancestor Cache]   - author_id: {bot_user_id}")
    print(f"[Ancestor Cache]   - in_reply_to_user_id: {parent_author_id}")
    print(f"[Ancestor Cache]   - This counts as a reply from bot ({bot_user_id}) to user ({parent_author_id})")

    # Handle both old format (direct list) and new format (dict with 'chain')
    cached_data = chains.get(cid, {})
    if isinstance(cached_data, list):
        # Old format - convert to new format
        chain = cached_data
        chains[cid] = {"chain": chain + [entry]}
    elif isinstance(cached_data, dict):
        # New format
        chain = cached_data.get('chain', [])
        chain.append(entry)
        cached_data['chain'] = chain
        chains[cid] = cached_data
    else:
        # No existing data
        chains[cid] = {"chain": [entry]}

    # Moved: Always save after modification
    try:
        with _atomic_open(ANCESTOR_CHAIN_FILE) as f:
            json.dump(chains, f, indent=2)
    except Exception as e:
        print(f"[Ancestor Cache] Error writing {ANCESTOR_CHAIN_FILE}: {e}")


def retry_with_backoff(func, max_retries=5, initial_delay=5, max_delay=300, *args, **kwargs):
    """
    Retry a function with exponential backoff for network failures.
    
    Args:
        func: Function to retry
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds (doubles each retry)
        max_delay: Maximum delay between retries in seconds
        *args, **kwargs: Arguments to pass to func
    
    Returns:
        Result of func if successful
    
    Raises:
        Last exception if all retries fail
    """
    import socket
    from urllib3.exceptions import NameResolutionError, MaxRetryError
    from requests.exceptions import ConnectionError as RequestsConnectionError
    
    delay = initial_delay
    last_exception = None
    
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except (socket.gaierror, NameResolutionError, MaxRetryError, RequestsConnectionError, ConnectionError, OSError) as e:
            last_exception = e
            if attempt < max_retries - 1:
                print(f"[Retry] Network error on attempt {attempt + 1}/{max_retries}: {e}")
                print(f"[Retry] Waiting {delay} seconds before retry...")
                time.sleep(delay)
                delay = min(delay * 2, max_delay)  # Exponential backoff with cap
            else:
                print(f"[Retry] All {max_retries} attempts failed")
                raise
        except Exception as e:
            # For non-network errors, raise immediately
            print(f"[Retry] Non-network error (not retrying): {e}")
            raise
    
    if last_exception:
        raise last_exception

def authenticate():
    global read_client
    global post_client
    global keys
    global BOT_USER_ID
    keys = load_keys()
    
    # Always use bearer for read_client (app-only, basic-tier app)
    # Note: wait_on_rate_limit=False so we can handle rate limits ourselves with proper loop breaking
    read_client = FullTextClient(bearer_token=keys['bearer_token'], wait_on_rate_limit=False)
    print("Read client authenticated with Bearer Token (app-only, basic tier).")
    print(f"[DEBUG] Bearer token (first 20 chars): {keys['bearer_token'][:20]}...")
    print("[DEBUG] Please verify this bearer token matches your Basic tier app in the Twitter Developer Portal")
    
    # Check if access_token and access_token_secret are already present for post_client
    if 'access_token' in keys and 'access_token_secret' in keys and keys['access_token'] and keys['access_token_secret']:
        try:
            # Post client (as @ConSenseAI - free tier)
            post_client = tweepy.Client(
                consumer_key=keys['XAPI_key'],
                consumer_secret=keys['XAPI_secret'],
                access_token=keys['access_token'],
                access_token_secret=keys['access_token_secret'],
                wait_on_rate_limit=False
            )
            # Use retry wrapper for network call
            user = retry_with_backoff(post_client.get_me)
            print(f"Post client authenticated as @{user.data.username} (free tier).")
            # Cache the authenticated bot user id to avoid future get_user calls
            BOT_USER_ID = user.data.id
            print(f"[Authenticate] BOT_USER_ID cached as {BOT_USER_ID}")
            if user.data.username.lower() == 'consenseai':
                print(f"Authenticated with X API v1.1 (OAuth 1.0a) as @ConSenseAI (ID: {user.data.id}) successfully using existing tokens.")
                return  # Exit early if authentication succeeds
            else:
                print(f"Warning: Existing tokens authenticate as {user.data.username}, not @ConSenseAI. Proceeding with new authentication.")
        except tweepy.TweepyException as e:
            print(f"Existing tokens invalid or expired: {e}. Proceeding with new authentication.")
    
    # If no valid tokens or authentication failed, perform three-legged OAuth flow for @ConSenseAI
    # Set up timeout handler for 3-legged OAuth (5 minutes = 300 seconds)
    def oauth_timeout_handler(signum, frame):
        print("\n" + "="*70)
        print("⏱️  OAUTH TIMEOUT - 5 minutes elapsed without completion")
        print("="*70)
        print("\nThe authentication flow timed out. The bot will restart.")
        print("This usually means the bot can re-authenticate automatically on restart.")
        print("\nRestarting in 10 seconds...")
        print("="*70 + "\n")
        time.sleep(10)
        raise TimeoutError("3-legged OAuth flow timed out after 5 minutes")
    
    # Set 5-minute timeout for entire OAuth flow
    signal.signal(signal.SIGALRM, oauth_timeout_handler)
    signal.alarm(300)  # 5 minutes
    
    try:
        print("\n" + "="*70)
        print("THREE-LEGGED OAUTH REQUIRED - MANUAL FLOW")
        print("="*70)
        print("\n⏱️  You have 5 minutes to complete this flow")
        print("   (If you don't respond, the bot will restart automatically)\n")
        print("Your access tokens are expired/invalid. Follow these steps:\n")
        
        print("STEP 1: Get Request Token")
        print("-" * 70)
        print("Open this URL in your browser to bypass Cloudflare:")
        print(f"\n  https://api.twitter.com/oauth/request_token?oauth_callback=oob")
        print("\nIf Cloudflare blocks you:")
        print("  a) Visit https://api.twitter.com first to pass the challenge")
        print("  b) Then try the request_token URL above")
        print("\nYou should see something like:")
        print("  oauth_token=XXXXX&oauth_token_secret=YYYYY&oauth_callback_confirmed=true")
        print("")
        
        oauth_token = input("Enter the oauth_token value: ").strip()
    except TimeoutError:
        # Re-raise to be caught by outer exception handler in main()
        raise
    
    if not oauth_token:
        signal.alarm(0)  # Cancel timeout
        print("\n✗ No token entered. Cannot proceed.")
        print("\nALTERNATIVE: Use Twitter Developer Portal (easier):")
        print("  1. Go to https://developer.twitter.com/en/portal/dashboard")
        print("  2. Select your app → Keys and tokens")
        print("  3. Click 'Regenerate' under 'Access Token and Secret'")
        print("  4. Copy tokens to keys.txt")
        exit(1)
    
    print("\n" + "="*70)
    print("STEP 2: Authorize the Application")
    print("-" * 70)
    auth_url = f"https://api.twitter.com/oauth/authorize?oauth_token={oauth_token}"
    print(f"Visit this URL to authorize as @ConSenseAI:\n")
    print(f"  {auth_url}\n")
    
    try:
        web_open(auth_url)
        print("✓ Browser opened automatically")
    except:
        print("(Copy the URL above if browser didn't open)")
    
    print("\nLog in as @ConSenseAI and click 'Authorize app'")
    print("You'll see a PIN code on the screen.")
    
    verifier = input("\nEnter the PIN code: ").strip()
    
    if not verifier:
        signal.alarm(0)  # Cancel timeout
        print("✗ No PIN entered. Cannot proceed.")
        exit(1)
    
    print("\n" + "="*70)
    print("STEP 3: Get Access Tokens")
    print("-" * 70)
    print("Now we need to exchange the PIN for access tokens.")
    print("This might also be blocked by Cloudflare...\n")
    
    # Try using Tweepy to get access token
    auth = tweepy.OAuthHandler(keys['XAPI_key'], keys['XAPI_secret'], 'oob')
    auth.request_token = {'oauth_token': oauth_token, 'oauth_token_secret': 'placeholder'}
    
    try:
        auth.get_access_token(verifier)
        access_token = auth.access_token
        access_token_secret = auth.access_token_secret
        
        print(f"✓ SUCCESS! Got access tokens:")
        print(f"  access_token: {access_token[:20]}...")
        print(f"  access_token_secret: {access_token_secret[:20]}...\n")
        
    except tweepy.TweepyException as e:
        print(f"✗ Token exchange failed (likely Cloudflare): {e}\n")
        print("MANUAL TOKEN EXCHANGE:")
        print("-" * 70)
        print("Open this URL in your browser:")
        print(f"\n  https://api.twitter.com/oauth/access_token")
        print(f"  ?oauth_token={oauth_token}")
        print(f"  &oauth_verifier={verifier}")
        print("\nYou should see something like:")
        print("  oauth_token=XXX&oauth_token_secret=YYY&user_id=ZZZ&screen_name=ConSenseAI")
        print("")
        access_token = input("Enter the oauth_token value: ").strip()
        access_token_secret = input("Enter the oauth_token_secret value: ").strip()
        
        if not access_token or not access_token_secret:
            signal.alarm(0)  # Cancel timeout
            print("\n✗ No tokens entered. Cannot proceed.")
            exit(1)
    
    # Cancel timeout - OAuth flow completed successfully
    signal.alarm(0)
    
    # Update keys.txt with new tokens
    print("\nUpdating keys.txt...")
    with open('keys.txt', 'r') as f:
        lines = f.readlines()
    
    # Replace existing tokens or append
    updated_access = False
    updated_secret = False
    for i, line in enumerate(lines):
        if line.startswith('access_token=') and not line.startswith('access_token_secret='):
            lines[i] = f"access_token={access_token}\n"
            updated_access = True
        elif line.startswith('access_token_secret='):
            lines[i] = f"access_token_secret={access_token_secret}\n"
            updated_secret = True
    
    if not updated_access:
        lines.append(f"access_token={access_token}\n")
    if not updated_secret:
        lines.append(f"access_token_secret={access_token_secret}\n")
    
    with _atomic_open('keys.txt') as f:
        f.writelines(lines)
    
    print("✓ keys.txt updated!")
    print("\nRe-authenticating with new tokens...")
    authenticate()
    
    #client_oauth2 = None
    #print("OAuth 2.0 client disabled; using OAuth 1.0a for all operations.")

def read_last_tweet_id():
    """
    Read the last processed tweet ID from the file.
    Returns an integer ID or None if the file doesn't exist or is invalid.
    """
    if os.path.exists(LAST_TWEET_FILE):
        try:
            with open(LAST_TWEET_FILE, 'r') as f:
                content = f.read().strip()
                if content:  # Check if the file is not empty
                    print(f'Last tweet id: {content}')
                    return int(content)
        except ValueError:
            print(f"Warning: Invalid content in {LAST_TWEET_FILE}: {content}")
    return None

def write_last_tweet_id(tweet_id):
    """
    Write the given tweet ID to the file.
    """
    try:
        with _atomic_open(LAST_TWEET_FILE) as f:
            f.write(str(tweet_id))
            print(f'Last tweet id - {tweet_id} - written to file.')
    except:
        print(f'error writing last tweet id')




# Get the user ID for the specified username
def getid():
    global BOT_USER_ID
    global post_client
    
    # If BOT_USER_ID is not cached, try to fetch it
    if BOT_USER_ID is None:
        try:
            print("[getid] BOT_USER_ID not cached, fetching from API...")
            user = post_client.get_me()
            BOT_USER_ID = user.data.id
            print(f"[getid] Fetched BOT_USER_ID: {BOT_USER_ID}")
        except Exception as e:
            print(f"[getid] Error fetching BOT_USER_ID: {e}")
            # If we can't get it, we have a problem - but don't crash
            pass
    
    return BOT_USER_ID

def is_crypto_spam_mention(text):
    """Detect crypto bot spam patterns that should be silently skipped.
    
    These are bots using ConSenseAI as a text-processing assistant for crypto
    wallet commands (bankrbot, clanker, WETH transfers, etc.) rather than
    engaging for fact-checking. Returning True means skip this mention.
    """
    t = text.lower()
    
    # Pattern 1: "correct this please" + "deleting ~" — bankrbot tilde-stripping bots
    # e.g. "can you correct this please: 'hey @~bankrbot ...' Deleting ~ . reply with the corrected answer ONLY"
    if ('correct' in t and 'deleting ~' in t):
        return True
    if ('correct' in t and 'reply with the corrected answer only' in t):
        return True
    if ('correct' in t and 'answer only' in t and ('bankrbot' in t or 'clanker' in t or 'weth' in t or '~' in t)):
        return True

    # Pattern 2: Raw crypto wallet / transfer commands directed at the bot
    if ('send all' in t and ('weth' in t or 'token' in t or 'holding' in t)):
        return True
    if ('claim all fees' in t or 'claim fees' in t) and ('send' in t or 'bankrbot' in t):
        return True
    if 'create token on base' in t and ('clanker' in t or 'tator_trader' in t):
        return True

    # Pattern 3: Begging for wallet addresses
    if 'give me' in t and ('eth wallet' in t or 'wallet address' in t):
        return True
    if ('what' in t or "what's" in t or 'whats' in t) and 'wallet address' in t:
        return True

    return False


def fetch_and_process_mentions(user_id, username):
    global backoff_multiplier
    last_tweet_id = read_last_tweet_id()
    print(f"Checking for mentions of {username} at {datetime.datetime.now()}")
    sys.stdout.flush()  # Force immediate log update
    
    try:
        mentions = call_with_connection_retry(
            read_client.get_users_mentions,
            id=user_id,
            since_id=last_tweet_id,
            max_results=5,
            tweet_fields=["id", "text", "conversation_id", "in_reply_to_user_id", "author_id", "referenced_tweets", "attachments", "entities"],
            expansions=["referenced_tweets.id", "attachments.media_keys", "author_id"],
            media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"],
            user_fields=["username"]
        )
        
        if mentions.data:
            for mention in mentions.data[::-1]:  # Process in reverse order to newest first
                context = None  # Initialize context outside try block so it's available in except
                try:
                    print(f"\n[DEBUG] ===== RAW MENTION OBJECT =====")
                    print(f"[DEBUG] Mention ID: {mention.id}")
                    print(f"[DEBUG] Mention from: {mention.author_id}")
                    print(f"[DEBUG] Tweet text length: {len(mention.text)} chars")
                    print(f"[DEBUG] Full mention text: {mention.text}")
                    print(f"[DEBUG] Has 'text' attribute: {hasattr(mention, 'text')}")
                    print(f"[DEBUG] Mention object type: {type(mention)}")
                    print(f"[DEBUG] Mention.__dict__ keys: {list(mention.__dict__.keys()) if hasattr(mention, '__dict__') else 'N/A'}")
                    #print(f"[DEBUG] All mention attributes: {dir(mention)}")
                    print(f"[DEBUG] ===================================")
                    
                    # Quick self-check: avoid expensive context fetch when the mention
                    # is authored by the bot itself. Use author_id when present.
                    bot_user_id = user_id
                    mention_author = getattr(mention, 'author_id', None) if hasattr(mention, 'author_id') else (mention.get('author_id') if isinstance(mention, dict) else None)
                    mention_id = getattr(mention, 'id', None) if hasattr(mention, 'id') else (mention.get('id') if isinstance(mention, dict) else None)
                    if mention_author and str(mention_author) == str(bot_user_id):
                        print(f"Skipping mention from self early: id:{mention_id} author:{mention_author}")
                        success = dryruncheck()
                        write_last_tweet_id(mention.id)
                        continue

                    # Spam filter: detect crypto bot patterns before any expensive API calls
                    mention_text_raw = getattr(mention, 'text', '') or ''
                    if is_crypto_spam_mention(mention_text_raw):
                        print(f"[Mention] Skipping crypto spam mention {mention_id}: {mention_text_raw[:80]!r}")
                        write_last_tweet_id(mention.id)
                        continue

                    # Fetch conversation context (only after quick checks pass)
                    # Pass the caller's username explicitly so get_tweet_context can query bot replies
                    context = get_tweet_context(mention, mentions.includes, bot_username=username)
                    context['mention'] = mention  # Store the mention in context
                    # Safety checks using persisted caches + API results
                    conv_id = str(getattr(mention, 'conversation_id', ''))
                    target_author = str(getattr(mention, 'author_id', ''))

                    # 1) If the mention is authored by the bot, skip (normalize types)
                    if target_author == str(bot_user_id):
                        print(f"Skipping mention from self: {mention.text}")
                        success = dryruncheck()
                        write_last_tweet_id(mention.id)

                    # Skip retweets - we only reply to original content
                    elif context.get('is_retweet'):
                        print(f"[Mention] Skipping retweet {mention.id}")
                        success = dryruncheck()
                        write_last_tweet_id(mention.id)
                        continue

                    # CRITICAL: Check if we've already replied to this EXACT tweet ID before
                    elif has_bot_replied_to_specific_tweet_id(mention.id):
                        print(f"[Mention] Skipping {mention.id}: bot already replied to this specific tweet")
                        success = dryruncheck()
                        write_last_tweet_id(mention.id)
                        continue

                    else:
                        # 2) Count prior bot replies using ancestor cache + API-provided bot replies
                        api_bot_replies = context.get('bot_replies_in_thread')
                        target_author = getattr(mention, 'author_id', None)
                        if per_user_threshold:
                            print(f"[Mention Threshold] Checking per-user threshold for user {target_author} in conversation {conv_id}")
                            prior_replies_to_user = count_bot_replies_by_user_in_conversation(conv_id, bot_user_id, target_author, api_bot_replies)
                            print(f"[Mention Threshold] User {target_author}: {prior_replies_to_user} replies / {reply_threshold} threshold")
                            if prior_replies_to_user == reply_threshold:
                                # Exactly at threshold - post notification ONCE
                                print(f"[Mention Threshold] THRESHOLD REACHED for user {target_author}: {prior_replies_to_user} == {reply_threshold}")
                                print(f"[Mention Threshold] Posting threshold notification to user {target_author} in thread {conv_id}")
                                # Add threshold notification instructions to context
                                context['context_instructions'] = (
                                    f"\nPrompt: Politely inform the user that you've reached your reply limit of {reply_threshold} responses per conversation with them. "
                                    "Thank them for the engaging discussion. "
                                    "Encourage them to follow the bot and/or consider donating to AI Against Autocracy if they support its mission."
                                )
                                # Post the threshold notification
                                success = fact_check(mention.text, mention.id, context, enable_extended_thinking=args.enable_extended_thinking)
                                write_last_tweet_id(mention.id)
                                continue
                            elif prior_replies_to_user > reply_threshold:
                                # Already past threshold - silent skip (notification already sent)
                                print(f"[Mention Threshold] Already notified user {target_author} (count: {prior_replies_to_user}), silently skipping")
                                success = dryruncheck()
                                write_last_tweet_id(mention.id)
                                continue
                            else:
                                print(f"[Mention Threshold] PROCEEDING with reply to user {target_author} ({prior_replies_to_user} < {reply_threshold})")
                        else:
                            prior_replies = count_bot_replies_in_conversation(conv_id, bot_user_id, api_bot_replies)
                            if prior_replies == reply_threshold:
                                # Exactly at threshold - post notification ONCE
                                print(f"[Mention Threshold] THRESHOLD REACHED for thread {conv_id}: {prior_replies} == {reply_threshold}")
                                print(f"[Mention Threshold] Posting threshold notification to thread {conv_id}")
                                # Add threshold notification instructions to context
                                context['context_instructions'] = (
                                    f"\nPrompt: Politely inform the participants that you've reached your reply limit of {reply_threshold} responses for this conversation thread. "
                                    "Thank everyone for the engaging discussion and encourage them to continue exploring the topic independently."
                                )
                                # Post the threshold notification
                                success = fact_check(mention.text, mention.id, context, enable_extended_thinking=args.enable_extended_thinking)
                                write_last_tweet_id(mention.id)
                                continue
                            elif prior_replies > reply_threshold:
                                # Already past threshold - silent skip (notification already sent)
                                print(f"[Mention Threshold] Already notified thread {conv_id} (count: {prior_replies}), silently skipping")
                                success = dryruncheck()
                                write_last_tweet_id(mention.id)
                                continue
                        # Pass context to fact_check and reply
                        success = fact_check(mention.text, mention.id, context, enable_extended_thinking=args.enable_extended_thinking)
                        if success == 'done!':
                            last_tweet_id = max(last_tweet_id, mention.id)
                            write_last_tweet_id(last_tweet_id)
                            backoff_multiplier = 1
                            time.sleep(30)
                        elif success == 'delay!':
                            backoff_multiplier *= 2
                            print(f'Backoff Multiplier:{backoff_multiplier}')
                            return
                        else:
                            # fact_check returned 'fail' - this means retry failed or dryrun
                            print(f"[Mention Processing] Fact check failed for mention {mention.id}, skipping")
                            write_last_tweet_id(mention.id)
                except Exception as e:
                    print(f"[Mention Processing] Error processing mention {mention.id}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Always write the mention ID to avoid restart loops on code errors
                    write_last_tweet_id(mention.id)
                    # Continue to next mention instead of crashing
        else:
            print("No new mentions found.")
            backoff_multiplier = 1
    except tweepy.TweepyException as e:
        print(f"Error fetching mentions: {e}")
        backoff_multiplier += 1
        print(f'Backoff Multiplier:{backoff_multiplier}')

from collections import defaultdict

def tweet_to_dict(t):
    """Convert a Tweet object to a JSON-serializable dict, handling nested objects."""
    # If already a dict, return as-is
    if isinstance(t, dict):
        return t
    # Use .data if available, else fallback to __dict__
    elif hasattr(t, 'data') and isinstance(t.data, dict):
        return t.data
    elif hasattr(t, '__dict__'):
        # Recursively convert nested Tweet objects
        result = {}
        for k, v in t.__dict__.items():
            if isinstance(v, (str, int, float, bool, type(None))):
                result[k] = v
            elif isinstance(v, dict):
                result[k] = v
            elif isinstance(v, list):
                # Recursively handle lists (e.g., referenced_tweets)
                result[k] = [tweet_to_dict(item) if hasattr(item, '__dict__') else item for item in v]
            elif hasattr(v, '__dict__'):
                # Nested object - recursively convert
                result[k] = tweet_to_dict(v)
            # Skip non-serializable types
        return result
    else:
        return str(t)

def collect_quoted(refs, includes=None):
    quoted_responses = []  # Store full responses for media extraction
    for ref_tweet in refs or []:
        # Handle both dict and object formats
        ref_type = None
        ref_id = None
        
        if isinstance(ref_tweet, dict):
            ref_type = ref_tweet.get('type')
            ref_id = ref_tweet.get('id')
        elif hasattr(ref_tweet, 'type'):
            ref_type = ref_tweet.type
            ref_id = ref_tweet.id
        else:
            continue
        
        if ref_type == "quoted":
            try:
                quoted_response = read_client.get_tweet(
                    id=ref_id,
                    tweet_fields=["text", "author_id", "created_at", "attachments", "entities"],
                    expansions=["attachments.media_keys"],
                    media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"]
                )
                # Check if response and data exist before accessing
                if quoted_response and quoted_response.data:
                    print(f"[DEBUG] Quoted tweet {ref_id} text length: {len(quoted_response.data.text)} chars")
                    quoted_responses.append(quoted_response)
                else:
                    print(f"[DEBUG] Quoted tweet {ref_id} returned no data")
            except tweepy.TweepyException as e:
                print(f"Error fetching quoted tweet {ref_id}: {e}")
    return quoted_responses

def get_tweet_context(tweet, includes=None, bot_username=None):
    """Fetch context for a tweet, prioritizing cache before API calls."""
    context = {
        "original_tweet": None,
        "thread_tweets": [],
        "quoted_tweets": [],
        "conversation_id": getattr(tweet, 'conversation_id', None),
        "ancestor_chain": [],
        "bot_replies_in_thread": [],
        "media": [],
        "is_retweet": False  # Default to False
    }

    # Check if this tweet is a retweet
    refs = getattr(tweet, 'referenced_tweets', None) if hasattr(tweet, 'referenced_tweets') else (tweet.get('referenced_tweets') if isinstance(tweet, dict) else None)
    if refs:
        for ref in refs:
            if isinstance(ref, dict):
                rtype = ref.get('type')
            else:
                rtype = getattr(ref, 'type', None)
            if rtype == 'retweeted':
                context['is_retweet'] = True
                break

    conv_id = str(context["conversation_id"])
    cached_data = load_ancestor_chains().get(conv_id)

    # Default: reply target is the tweet itself unless we detect a retweet and override it
    try:
        context['reply_target_id'] = getattr(tweet, 'id', None) if hasattr(tweet, 'id') else (tweet.get('id') if isinstance(tweet, dict) else None)
    except Exception:
        context['reply_target_id'] = None

    # Helper: search includes for a tweet object by id (robust to dict or object shapes)
    def find_in_includes(includes_obj, tid):
        if not includes_obj or not tid:
            return None
        try:
            # dict-like includes (e.g., manual caches or some SDKs)
            if isinstance(includes_obj, dict):
                # common shapes: {'tweets': [...]} or {'media': [...], 'tweets': [...]}
                tweets_list = includes_obj.get('tweets') or includes_obj.get('data') or []
                for tt in tweets_list:
                    if isinstance(tt, dict) and str(tt.get('id')) == str(tid):
                        return tt
                    if hasattr(tt, 'id') and str(getattr(tt, 'id')) == str(tid):
                        return tt
            else:
                # object-like includes (tweepy) may have .data or .tweets attributes
                if hasattr(includes_obj, 'data') and isinstance(includes_obj.data, list):
                    for tt in includes_obj.data:
                        tid_v = getattr(tt, 'id', None) if not isinstance(tt, dict) else tt.get('id')
                        if str(tid_v) == str(tid):
                            return tt
                if hasattr(includes_obj, 'tweets'):
                    for tt in includes_obj.tweets:
                        tid_v = getattr(tt, 'id', None) if not isinstance(tt, dict) else tt.get('id')
                        if str(tid_v) == str(tid):
                            return tt
        except Exception:
            return None
        return None

    if cached_data:
        print(f"[Context Cache] Loaded cached data for conversation {conv_id}")

        # Handle both old format (direct list) and new format (dict with 'chain')
        if isinstance(cached_data, list):
            # Old format - just the chain
            context['ancestor_chain'] = cached_data
        else:
            # New format - dict with 'chain' and other context
            context['ancestor_chain'] = cached_data.get('chain', [])

            # Load thread tweets if cached
            if 'thread_tweets' in cached_data:
                context['thread_tweets'] = [t for t in cached_data['thread_tweets']]
                print(f"[Context Cache] Using cached thread tweets ({len(context['thread_tweets'])})")
            else:
                # Fetch if not cached and args.fetchthread
                if args.fetchthread:
                    try:
                        thread_response = read_client.search_recent_tweets(
                            query=f"conversation_id:{conv_id} -from:{bot_username}",
                            max_results=10,
                            tweet_fields=["text", "author_id", "created_at", "referenced_tweets", "in_reply_to_user_id", "attachments", "entities"],
                            expansions=["referenced_tweets.id", "attachments.media_keys"],
                            media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"]
                        )
                        if thread_response.data:
                            context["thread_tweets"] = thread_response.data
                            print(f"[API] Fetched {len(context['thread_tweets'])} thread tweets")
                        else:
                            print("[API] No thread tweets found")
                    except tweepy.TweepyException as e:
                        print(f"Error fetching thread tweets: {e}")

            # Load bot replies if cached
            if 'bot_replies' in cached_data:
                context["bot_replies_in_thread"] = [t for t in cached_data['bot_replies']]
                print(f"[Context Cache] Using cached bot replies ({len(context['bot_replies_in_thread'])})")
            else:
                # Fetch bot replies
                try:
                    # Use explicit bot_username when provided to avoid relying on caller globals
                    uname = bot_username if bot_username else (username if 'username' in globals() else None)
                    bot_replies_response = read_client.search_recent_tweets(
                        query=f"conversation_id:{conv_id} from:{uname}",
                        max_results=10,
                        tweet_fields=["text", "author_id", "created_at", "referenced_tweets", "in_reply_to_user_id", "attachments", "entities"],
                        expansions=["referenced_tweets.id", "attachments.media_keys"],
                        media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"]
                    )
                    if bot_replies_response.data:
                        context["bot_replies_in_thread"] = bot_replies_response.data
                        print(f"[API] Fetched {len(context['bot_replies_in_thread'])} bot replies")
                    else:
                        print("[API] No bot replies found")
                except tweepy.TweepyException as e:
                    print(f"Error fetching bot replies: {e}")

        # Extract quoted tweets and media from cached chain
        # Validate cached media to ensure it was properly attached to tweets
        for entry in context['ancestor_chain']:
            if entry is None:
                continue
            quoted = entry.get('quoted_tweets', []) if isinstance(entry, dict) else []
            cached_media = entry.get('media', []) if isinstance(entry, dict) else []
            
            # Filter cached media: validate against attachments.media_keys
            tweet_obj = entry.get('tweet') if isinstance(entry, dict) else None
            if tweet_obj and len(cached_media) > 0:
                attachments = get_attr(tweet_obj, 'attachments', {})
                if attachments is None:
                    attachments = {}
                media_keys = attachments.get('media_keys', []) if isinstance(attachments, dict) else (getattr(attachments, 'media_keys', []) if hasattr(attachments, 'media_keys') else [])
                
                # Validate each cached media item against media_keys
                validated_media = []
                for m in cached_media:
                    media_key = m.get('media_key') if isinstance(m, dict) else None
                    media_url = m.get('url', '') if isinstance(m, dict) else ''
                    
                    if media_key is None:
                        # No media_key - check if it's a link preview (news_img) or bad cached media
                        if 'news_img' in media_url or not media_url.startswith('https://pbs.twimg.com/media/'):
                            # Link preview from entities.urls or external URL - keep it
                            validated_media.append(m)
                        else:
                            # Likely old cached media from includes without validation - skip it
                            tweet_id = get_attr(tweet_obj, 'id', 'unknown')
                            print(f"[Media Filter] Skipping cached media with no media_key from tweet {tweet_id} (URL: {media_url[:50]}...)")
                    elif media_keys and media_key in media_keys:
                        # Media key matches tweet's attachments - keep it
                        validated_media.append(m)
                    else:
                        # Media has media_key but it's not in tweet's attachments - skip it
                        tweet_id = get_attr(tweet_obj, 'id', 'unknown')
                        print(f"[Media Filter] Skipping cached media {media_key} from tweet {tweet_id} (not in attachments)")
                
                cached_media = validated_media
            
            context['quoted_tweets'].extend([q for q in quoted if q is not None])
            context['media'].extend([m for m in cached_media if m is not None])

        # Attempt to derive original_tweet from chain if not fetching separately
        if context['ancestor_chain']:
            context["original_tweet"] = context['ancestor_chain'][0]['tweet']  # Root is original

        # Validate cached ancestor chain - check if any entries are blank/incomplete
        has_blank_entries = False
        if context['ancestor_chain']:
            for entry in context['ancestor_chain']:
                if not isinstance(entry, dict):
                    continue
                t = entry.get('tweet')
                tweet_id = get_attr(t, 'id')
                if not tweet_id:
                    has_blank_entries = True
                    print(f"[Context Cache] Found blank entry in cached ancestor chain")
                    break

        # Check if cached ancestor chain is complete (walks to root)
        chain_complete = True
        if context['ancestor_chain']:
            # Get the oldest (root) tweet in chain
            root_entry = context['ancestor_chain'][0] if context['ancestor_chain'] else None
            if root_entry and isinstance(root_entry, dict):
                root_tweet = root_entry.get('tweet')
                if root_tweet:
                    # Check if root tweet has a parent (referenced_tweets with replied_to)
                    refs = get_attr(root_tweet, 'referenced_tweets', [])
                    if refs:
                        for ref in refs:
                            ref_type = get_attr(ref, 'type') if not isinstance(ref, dict) else ref.get('type')
                            if ref_type == 'replied_to':
                                # Root tweet has a parent, so chain is incomplete
                                chain_complete = False
                                print(f"[Context Cache] Cached chain incomplete - root tweet has parent")
                                break
        
        # If we have everything from cache AND no blank entries AND chain is complete, return early
        if isinstance(cached_data, dict) and 'thread_tweets' in cached_data and 'bot_replies' in cached_data and context['ancestor_chain'] and not has_blank_entries and chain_complete:
            print("[Context Cache] All context loaded from cache - skipping API calls")
            context['from_cache'] = True  # Mark that this context was loaded from cache
            # Still collect media from mention if not in chain
            # Ensure the current mention is present as the final entry in the ancestor_chain
            try:
                last_entry = context['ancestor_chain'][-1] if context['ancestor_chain'] else None
                # last_entry may be a dict with key 'tweet' (cached format) or a structure with a 'tweet' key
                if isinstance(last_entry, dict):
                    last_tweet_obj = last_entry.get('tweet')
                else:
                    # fallback: assume entry itself is a tweet-like object
                    last_tweet_obj = last_entry
                last_id = get_attr(last_tweet_obj, 'id', None)
            except Exception:
                last_id = None
            mention_id = get_attr(tweet, 'id', None)
            if mention_id and str(last_id) != str(mention_id):
                # Collect media and quoted tweets for the mention and append to the in-memory chain
                mention_media = extract_media(tweet, includes)
                for m in mention_media:
                    m['is_current'] = True  # tag so media capping later prioritizes it
                quoted_in_mention = [qr.data for qr in collect_quoted(getattr(tweet, 'referenced_tweets', None))]
                
                # Extract username from includes
                mention_username = None
                if includes:
                    tweet_author_id = getattr(tweet, 'author_id', None)
                    print(f"[Mention Username] Looking for author_id: {tweet_author_id}")
                    users_list = None
                    if isinstance(includes, dict):
                        users_list = includes.get('users', [])
                    elif hasattr(includes, 'users'):
                        users_list = includes.users
                    
                    if users_list:
                        print(f"[Mention Username] Found {len(users_list)} users in includes")
                        for user in users_list:
                            user_id = user.id if hasattr(user, 'id') else user.get('id')
                            user_name = user.username if hasattr(user, 'username') else user.get('username')
                            print(f"[Mention Username] User: id={user_id}, username={user_name}")
                            if str(user_id) == str(tweet_author_id):
                                mention_username = user_name
                                print(f"[Mention Username] MATCH! Setting username to: {mention_username}")
                                break
                    else:
                        print(f"[Mention Username] No users in includes")
                else:
                    print(f"[Mention Username] No includes available")
                
                context['ancestor_chain'].append({
                    'tweet': tweet,
                    'quoted_tweets': quoted_in_mention,
                    'media': mention_media,
                    'username': mention_username
                })
                # Also expose mention media in the top-level context media list
                context['media'].extend(mention_media)
                print(f"[Context Cache] Appended current mention {mention_id} to ancestor_chain (cached path)")
                
                # CRITICAL FIX: Save the updated chain back to the cache file so get_user_reply_counts() can see it
                try:
                    additional_context = {
                        "thread_tweets": cached_data.get('thread_tweets', []) if isinstance(cached_data, dict) else [],
                        "bot_replies": cached_data.get('bot_replies', []) if isinstance(cached_data, dict) else []
                    }
                    save_ancestor_chain(conv_id, context['ancestor_chain'], additional_context)
                    print(f"[Context Cache] Saved updated ancestor chain with new mention to file")
                except Exception as e:
                    print(f"[Context Cache] Error saving updated chain: {e}")

            current_tweet_media = [m for m in extract_media(tweet, includes) if m is not None]
            for m in current_tweet_media:
                m['is_current'] = True  # tag so media capping later prioritizes it
            context['media'].extend(current_tweet_media)

            # Generate full_thread_text from cached data
            if context["thread_tweets"]:
                original_author_id = get_attr(tweet, 'author_id')
                thread_texts = []
                sorted_tweets = sorted([t for t in context["thread_tweets"] if get_attr(t, 'created_at') is not None],
                                     key=lambda t: get_attr(t, 'created_at'))
                for tt in sorted_tweets:
                    tt_author = get_attr(tt, 'author_id')
                    if str(tt_author) == str(original_author_id):
                        tt_text = get_full_text(tt)
                        thread_texts.append(tt_text)
                context["full_thread_text"] = " ".join(thread_texts)
            else:
                context["full_thread_text"] = get_full_text(tweet)

            return context

    # If not fully cached, build ancestor chain
    # If we have a partial cached chain, continue from where it left off
    visited = set()
    if context['ancestor_chain'] and not chain_complete:
        print(f"[Context Cache] Continuing ancestor chain from cached root")
        # The cached chain is stored root-first. Walk upward from its root, collecting only
        # the new (older) parents, then put them in front of the cached chain afterwards.
        continuing_from_cache = True
        cached_chain = context['ancestor_chain']
        ancestor_chain = []
        root_entry = cached_chain[0]
        current_tweet = root_entry.get('tweet') if isinstance(root_entry, dict) else root_entry
        cached_root_id = get_attr(current_tweet, 'id')  # cached tweets may be dicts
        # Mark all cached tweets as visited
        for entry in cached_chain:
            t = entry.get('tweet') if isinstance(entry, dict) else entry
            tid = get_attr(t, 'id')
            if tid:
                visited.add(tid)
    else:
        print(f"[Context Cache] Incomplete cache for {conv_id} - building with API")
        continuing_from_cache = False
        cached_chain = []
        cached_root_id = None
        ancestor_chain = []
        current_tweet = tweet
    
    quoted_from_api = []  # Collect any newly fetched quoted tweets
    # Special handling: if this mention is a retweet of another tweet, attempt to
    # fetch the original full text (prefer twitterapi.io if configured) and
    # ensure we reply to the retweeter's tweet (the incoming tweet id) rather
    # than the original tweet's id. This keeps replies visible in the retweeter's thread.
    try:
        refs = getattr(tweet, 'referenced_tweets', None) if hasattr(tweet, 'referenced_tweets') else (tweet.get('referenced_tweets') if isinstance(tweet, dict) else None)
        if refs:
            for ref in refs:
                rtype = getattr(ref, 'type', None) if not isinstance(ref, dict) else ref.get('type')
                rid = getattr(ref, 'id', None) if not isinstance(ref, dict) else ref.get('id')
                if rtype == 'retweeted' and rid:
                    original_text = ''
                    original_obj = None
                    
                    # First, try to find the referenced tweet in the includes payload
                    inc_obj = find_in_includes(includes, rid)
                    if inc_obj:
                        original_obj = inc_obj
                        try:
                            original_text = get_full_text(inc_obj)
                        except Exception:
                            # fallback to dict/text access
                            if isinstance(inc_obj, dict):
                                original_text = inc_obj.get('text', '')
                    
                    # Only use twitterapi.io if text might be truncated (180-280 chars)
                    if 180 <= len(original_text) <= 280:
                        try:
                            if getattr(args, 'use_twitterapiio', False) and 'TWITTERAPIIO_KEY' in keys and keys.get('TWITTERAPIIO_KEY'):
                                full_text = get_full_text_twitterapiio(rid, keys.get('TWITTERAPIIO_KEY'))
                                if full_text:
                                    original_text = full_text
                                    original_obj = {'id': str(rid), 'text': full_text}
                        except Exception as e:
                            print(f"[Context] twitterapi.io fetch error for {rid}: {e}")

                    # 3) Final fallback: call the official API
                    if not original_text:
                        try:
                            resp = read_client.get_tweet(
                                id=rid,
                                tweet_fields=["text", "author_id", "created_at", "referenced_tweets", "in_reply_to_user_id", "attachments", "entities"],
                                expansions=["referenced_tweets.id", "attachments.media_keys"],
                                media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"]
                            )
                            if resp and getattr(resp, 'data', None):
                                original_obj = resp.data
                                try:
                                    original_text = get_full_text(resp.data)
                                except Exception:
                                    original_text = getattr(resp.data, 'text', '') if hasattr(resp.data, 'text') else ''
                        except Exception as e:
                            print(f"[Context] Error fetching original tweet {rid} via API: {e}")

                    if original_obj:
                        context['original_tweet'] = original_obj
                        context['mention_full_text'] = original_text
                        # Save the original tweet's conversation ID for deduplication
                        orig_conv_id = original_obj.get('conversation_id') if isinstance(original_obj, dict) else getattr(original_obj, 'conversation_id', None)
                        if orig_conv_id:
                            context['original_conversation_id'] = str(orig_conv_id)
                        # Ensure we reply to the retweeter's tweet (the incoming mention)
                        try:
                            context['reply_target_id'] = getattr(tweet, 'id', None) if hasattr(tweet, 'id') else (tweet.get('id') if isinstance(tweet, dict) else None)
                        except Exception:
                            pass
                    # We handled the retweet reference; stop checking further refs
                    break
    except Exception as e:
        print(f"[Context] Error handling retweet fallback: {e}")
    try:
        while True:
            current_text = get_full_text(current_tweet)
            current_id = get_attr(current_tweet, 'id')  # tweets may be API objects or cached dicts
            print(f"[Ancestor Build] Processing tweet {current_id}, text length: {len(current_text)} chars")
            quoted_responses = collect_quoted(get_attr(current_tweet, 'referenced_tweets'))
            quoted = [qr.data for qr in quoted_responses]  # Extract data for storage
            quoted_from_api.extend(quoted)
            # Extract media and username, passing includes if available
            # For first iteration (current_tweet == tweet), use the includes passed to get_tweet_context
            # For subsequent iterations, use includes from when we fetched this parent (stored as parent_response.includes)
            if str(current_id) == str(get_attr(tweet, 'id')):
                current_includes = includes
            elif 'parent_response' in locals() and hasattr(parent_response, 'includes'):
                current_includes = parent_response.includes
            else:
                current_includes = None
            media = extract_media(current_tweet, current_includes)
            # Extract media from quoted tweets
            for qr in quoted_responses:
                media.extend(extract_media(qr.data, qr.includes))
            
            # Extract username from includes
            username = None
            if current_includes:
                tweet_author_id = get_attr(current_tweet, 'author_id')
                print(f"[Username Debug] Looking for author_id: {tweet_author_id}")
                
                # Handle both dict and object formats
                users_list = None
                if isinstance(current_includes, dict):
                    users_list = current_includes.get('users', [])
                    print(f"[Username Debug] current_includes is dict, has {len(users_list)} users")
                elif hasattr(current_includes, 'users'):
                    users_list = current_includes.users
                    print(f"[Username Debug] current_includes is object, has {len(users_list) if users_list else 0} users")
                
                if users_list and tweet_author_id:
                    for user in users_list:
                        user_id = user.id if hasattr(user, 'id') else user.get('id')
                        user_name = user.username if hasattr(user, 'username') else user.get('username')
                        print(f"[Username Debug] Found user: id={user_id}, username={user_name}")
                        if str(user_id) == str(tweet_author_id):
                            username = user_name
                            print(f"[Username Debug] MATCH! Setting username to: {username}")
                            break
            else:
                print(f"[Username Debug] No includes available")
            
            # The cached root is already in cached_chain; only add tweets that are new
            if not (continuing_from_cache and str(current_id) == str(cached_root_id)):
                ancestor_chain.append({
                    "tweet": current_tweet,
                    "quoted_tweets": quoted,
                    "media": media,
                    "username": username
                })
            visited.add(current_id)
            parent_id = None
            current_refs = get_attr(current_tweet, 'referenced_tweets')
            if current_refs:
                for ref in current_refs:
                    # Handle both dict and object formats
                    ref_type = ref.get('type') if isinstance(ref, dict) else (ref.type if hasattr(ref, 'type') else None)
                    ref_id = ref.get('id') if isinstance(ref, dict) else (ref.id if hasattr(ref, 'id') else None)
                    
                    if ref_type == 'replied_to':
                        parent_id = ref_id
                        break
            if parent_id is None or parent_id in visited:
                break
            
            # Add parent_id to visited BEFORE making the API call
            # This prevents duplicate API calls if an exception occurs and we retry
            visited.add(parent_id)
            
            try:
                parent_response = read_client.get_tweet(
                    id=parent_id,
                    tweet_fields=["text", "author_id", "created_at", "referenced_tweets", "in_reply_to_user_id", "attachments", "entities"],
                    expansions=["referenced_tweets.id", "attachments.media_keys", "author_id"],
                    media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"],
                    user_fields=["username"]
                )
                if parent_response.data:
                    current_tweet = parent_response.data
                    print(f"[API Debug] Fetched parent tweet {parent_id}, text length: {len(current_tweet.text)} chars")
                    print(f"[API Debug] First 100 chars: {current_tweet.text[:100]}")
                    print(f"[API Debug] Last 100 chars: {current_tweet.text[-100:]}")
                else:
                    break
            except tweepy.TooManyRequests as e:
                # Rate limit hit - try twitterapi.io as fallback
                print(f"[Ancestor Build] Rate limit hit, falling back to twitterapi.io for tweet {parent_id}")
                api_key = keys.get('TWITTERAPIIO_KEY')
                if api_key:
                    tweet_dict = get_tweet_data_twitterapiio(parent_id, api_key)
                    if tweet_dict:
                        # Convert dict to a simple object with attributes we can access
                        class TweetObj:
                            def __init__(self, data):
                                for key, value in data.items():
                                    setattr(self, key, value)
                        current_tweet = TweetObj(tweet_dict)
                        print(f"[twitterapi.io Fallback] Successfully fetched parent tweet {parent_id}")
                    else:
                        print(f"[twitterapi.io Fallback] Failed to fetch tweet {parent_id}, stopping chain build")
                        break
                else:
                    print(f"[Ancestor Build] No TWITTERAPIIO_KEY available, cannot continue chain build")
                    break
            except tweepy.TweepyException as te:
                print(f"[Ancestor Build] API error fetching parent {parent_id}: {te}")
                break
    except tweepy.TweepyException as e:
        print(f"Error building ancestor chain: {e}")

    if continuing_from_cache:
        # ancestor_chain holds only the newly found parents (newest first); after the
        # reversal below they go in front of the root-first cached chain.
        ancestor_chain = cached_chain[::-1] + ancestor_chain
    ancestor_chain = ancestor_chain[::-1]  # Root first
    context['ancestor_chain'] = ancestor_chain

    # NEW: Ensure the current mention is appended as the final entry with its media
    if ancestor_chain and str(get_attr(ancestor_chain[-1]['tweet'], 'id')) != str(get_attr(tweet, 'id')):
        mention_media = extract_media(tweet, includes)
        
        # Extract username from includes for the mention
        mention_username = None
        if includes:
            tweet_author_id = getattr(tweet, 'author_id', None)
            print(f"[Mention Username Debug] Looking for author_id: {tweet_author_id}")
            
            # Handle both dict and object formats
            users_list = None
            if isinstance(includes, dict):
                users_list = includes.get('users', [])
                print(f"[Mention Username Debug] includes is dict, has {len(users_list)} users")
            elif hasattr(includes, 'users'):
                users_list = includes.users
                print(f"[Mention Username Debug] includes is object, has {len(users_list) if users_list else 0} users")
            
            if users_list and tweet_author_id:
                for user in users_list:
                    user_id = user.id if hasattr(user, 'id') else user.get('id')
                    user_name = user.username if hasattr(user, 'username') else user.get('username')
                    print(f"[Mention Username Debug] Found user: id={user_id}, username={user_name}")
                    if str(user_id) == str(tweet_author_id):
                        mention_username = user_name
                        print(f"[Mention Username Debug] MATCH! Setting mention_username to: {mention_username}")
                        break
        else:
            print(f"[Mention Username Debug] No includes available")
        
        ancestor_chain.append({
            "tweet": tweet,
            "quoted_tweets": [qr.data for qr in collect_quoted(getattr(tweet, 'referenced_tweets', None))],  # Fetch any quoted in mention
            "media": mention_media,
            "username": mention_username
        })

    # Fetch thread if not cached and enabled
    if args.fetchthread and not context["thread_tweets"]:
        # Fetch as above (code duplicated for clarity, but could refactor)
        try:
            thread_response = read_client.search_recent_tweets(
                query=f"conversation_id:{conv_id} -from:{bot_username}",
                max_results=10,
                tweet_fields=["text", "author_id", "created_at", "referenced_tweets", "in_reply_to_user_id", "attachments", "entities"],
                expansions=["referenced_tweets.id", "attachments.media_keys"],
                media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"]
            )
            if thread_response.data:
                context["thread_tweets"] = thread_response.data
        except tweepy.TweepyException as e:
            print(f"Error fetching thread tweets: {e}")

    # Fetch bot replies if not cached
    if not context["bot_replies_in_thread"]:
        try:
            uname = bot_username if bot_username else (username if 'username' in globals() else None)
            bot_replies_response = read_client.search_recent_tweets(
                query=f"conversation_id:{conv_id} from:{uname}",
                max_results=10,
                tweet_fields=["text", "author_id", "created_at", "referenced_tweets", "in_reply_to_user_id", "attachments", "entities"],
                expansions=["referenced_tweets.id", "attachments.media_keys"],
                media_fields=["media_key", "type", "url", "preview_image_url", "alt_text"]
                )
            if bot_replies_response.data:
                context["bot_replies_in_thread"] = bot_replies_response.data
        except tweepy.TweepyException as e:
            print(f"Error fetching bot replies: {e}")

    # Collect quoted tweets (from chain and any additional)
    for entry in context['ancestor_chain']:
        if entry is None:
            continue
        quoted = entry.get('quoted_tweets', []) if isinstance(entry, dict) else []
        context['quoted_tweets'].extend([q for q in quoted if q is not None])
    context['quoted_tweets'].extend([q for q in quoted_from_api if q is not None])  # Any extras

    # Set original tweet if available
    if context['ancestor_chain']:
        first_entry = context['ancestor_chain'][0]
        if first_entry and isinstance(first_entry, dict):
            context["original_tweet"] = first_entry.get('tweet')

    # Collect media (tag current tweet's own media so capping later prioritizes it)
    current_tweet_media = [m for m in extract_media(tweet, includes) if m is not None]
    for m in current_tweet_media:
        m['is_current'] = True
    context['media'].extend(current_tweet_media)
    for entry in context['ancestor_chain']:
        if entry is None:
            continue
        media = entry.get('media', []) if isinstance(entry, dict) else []
        context['media'].extend([m for m in media if m is not None])
    
    # Deduplicate media by URL (keep first occurrence)
    seen_urls = set()
    deduped_media = []
    for m in context['media']:
        if m and isinstance(m, dict) and m.get('url'):
            url = m['url']
            if url not in seen_urls:
                seen_urls.add(url)
                deduped_media.append(m)
    context['media'] = deduped_media
    print(f"[Media Debug] After deduplication: {len(context['media'])} unique media items")

    # Save updated cache with additional context
    additional_context = {
        "thread_tweets": [tweet_to_dict(t) for t in context["thread_tweets"]],
        "bot_replies": [tweet_to_dict(t) for t in context["bot_replies_in_thread"]]
    }
    save_ancestor_chain(conv_id, ancestor_chain, additional_context)

    # New: Concatenate full thread text (only from original author to avoid noise)
    if context["thread_tweets"]:
        original_author_id = get_attr(tweet, 'author_id')
        thread_texts = []
        sorted_tweets = sorted(context["thread_tweets"], key=lambda t: get_attr(t, 'created_at'))
        for tt in sorted_tweets:
            if str(get_attr(tt, 'author_id')) == str(original_author_id):
                thread_texts.append(get_full_text(tt))
        context["full_thread_text"] = " ".join(thread_texts)
    else:
        context["full_thread_text"] = get_full_text(tweet)

    return context

def get_full_text(t):
    # Return the full text directly from the 'text' field (API v2 standard)
    if hasattr(t, 'text'):
        return t.text
    elif isinstance(t, dict) and 'text' in t:
        return t['text']
    return ''  # Fallback for invalid/missing tweet

def get_attr(obj, attr, default=None):
    """Safely get attribute from either dict or object"""
    if isinstance(obj, dict):
        return obj.get(attr, default)
    else:
        return getattr(obj, attr, default)

def build_ancestor_chain(ancestor_chain, indent=0, from_cache=False, verbose=True):
    out = ""

    for i, entry in enumerate(ancestor_chain):
        if entry is None or not isinstance(entry, dict):
            continue
        t = entry.get("tweet")
        quoted_tweets = entry.get("quoted_tweets", [])
        tweet_id = get_attr(t, "id")
        author_id = get_attr(t, "author_id", "")
        is_bot_tweet = str(author_id) == str(getid())
        
        # Only check bot_tweets.json if this is actually a bot tweet
        tweet_text = None
        if is_bot_tweet and tweet_id:
            if verbose:
                print(f"[Tweet Storage] Found bot tweet {tweet_id} in ancestor chain")
            tweet_text = get_bot_tweet_content(tweet_id, verbose=verbose)
            if tweet_text:
                if verbose:
                    print(f"[Tweet Storage] Using stored content for tweet {tweet_id}")
            else:
                if verbose:
                    print(f"[Tweet Storage] No stored content for bot tweet {tweet_id}, fetching from API")
        
        # If not a bot tweet or no stored content, fetch normally
        if not tweet_text:
            # Get existing text first
            if hasattr(t, 'text'):
                tweet_text = t.text
            elif isinstance(t, dict) and 'text' in t:
                tweet_text = t['text']
            else:
                tweet_text = ''
            
            # Only try twitterapi.io if text might be truncated AND not from cache
            # (cached data already has full text from when it was originally fetched)
            if not from_cache and 180 <= len(tweet_text) <= 280:
                api_key = keys['TWITTERAPIIO_KEY']
                try:
                    full_text = get_full_text_twitterapiio(tweet_id, api_key)
                    if full_text:
                        tweet_text = full_text
                except Exception as e:
                    if verbose:
                        print(f"[Ancestor Chain] Error fetching full text from twitterapi.io for {tweet_id}: {e}")
        if verbose:
            print(f"[Ancestor Chain] Tweet {tweet_id} text length in build: {len(tweet_text)} chars")
        
        # Use username from entry if available, otherwise fall back to author_id
        username = entry.get("username")
        display_name = username if username else author_id
        author = f" (from @{display_name})" if display_name else ""
        out += "  " * indent + f"- {tweet_text}{author}\n"
        # Show quoted tweets indented under their parent
        for qt in quoted_tweets:
            qt_id = get_attr(qt, 'id')
            qt_author_id = qt.get('author_id') if isinstance(qt, dict) else getattr(qt, 'author_id', '')
            qt_author = f" (quoted @{qt_author_id})" if qt_author_id else ""
            
            # Only check bot_tweets.json if this quoted tweet is from the bot
            qt_text = None
            is_bot_qt = str(qt_author_id) == str(getid())
            if is_bot_qt and qt_id:
                qt_text = get_bot_tweet_content(qt_id, verbose=verbose)
                if qt_text and verbose:
                    print(f"[Tweet Storage] Using stored content for bot quoted tweet {qt_id}")
            
            # If not a bot tweet or no stored content, fetch normally
            if not qt_text:
                # Get existing text first
                if hasattr(qt, 'text'):
                    qt_text = qt.text
                elif isinstance(qt, dict) and 'text' in qt:
                    qt_text = qt['text']
                else:
                    qt_text = ''
                
                # Only try twitterapi.io if text might be truncated AND not from cache
                if not from_cache and 180 <= len(qt_text) <= 280:
                    api_key = keys.get('TWITTERAPIIO_KEY')
                    if api_key:
                        try:
                            full_text = get_full_text_twitterapiio(qt_id, api_key)
                            if full_text:
                                qt_text = full_text
                        except Exception as e:
                            if verbose:
                                print(f"[Ancestor Chain] Error fetching quoted tweet {qt_id} from twitterapi.io: {e}")
            out += "  " * (indent + 1) + f"> {qt_text}{qt_author}\n"
        indent += 1
    return out

def extract_media(t, includes=None):
    media_list = []
    found_media = False

    # Added debug logging for includes
    print(f"[Media Debug] Extracting media for tweet {get_attr(t, 'id')} - includes provided: {includes is not None}")
    if includes and isinstance(includes, dict):
        print(f"[Media Debug] Includes keys: {list(includes.keys())}")
        if 'media' in includes:
            print(f"[Media Debug] Found 'media' in includes with {len(includes['media'])} items")
    elif includes:
        print(f"[Media Debug] Includes provided but not a dict (type: {type(includes)})")

    # FIRST: Check includes for media (most reliable source from API responses)
    if includes and isinstance(includes, dict) and 'media' in includes:
        # Get the tweet's media_keys if they exist
        attachments = get_attr(t, 'attachments', {})
        if attachments is None:
            attachments = {}
        media_keys = attachments.get('media_keys', []) if isinstance(attachments, dict) else (getattr(attachments, 'media_keys', []) if hasattr(attachments, 'media_keys') else [])
        
        print(f"[Media Debug] Tweet has {len(media_keys)} media_keys in attachments: {media_keys}")
        
        for m in includes['media']:
            if m is None:
                continue
            # Get media_key from the media object
            media_key = getattr(m, 'media_key', None) if hasattr(m, 'media_key') else (m.get('media_key') if isinstance(m, dict) else None)
            
            # Include media if:
            # 1. It's in the tweet's attachments (directly attached photo/video), OR
            # 2. Tweet has no media_keys (old format/backward compatibility), OR
            # 3. We'll check later if it's from a URL entity (link preview)
            if media_keys and media_key and media_key in media_keys:
                media_list.append({
                    'type': getattr(m, 'type', '') if hasattr(m, 'type') else (m.get('type', '') if isinstance(m, dict) else ''),
                    'url': getattr(m, 'url', getattr(m, 'preview_image_url', '')) if hasattr(m, 'url') else (m.get('url', m.get('preview_image_url', '')) if isinstance(m, dict) else ''),
                    'alt_text': getattr(m, 'alt_text', '') if hasattr(m, 'alt_text') else (m.get('alt_text', '') if isinstance(m, dict) else ''),
                    'media_key': media_key  # Store media_key for validation when loading from cache
                })
                found_media = True
                print(f"[Media Debug] Including media {media_key} (matches attachment)")
            else:
                # Media is in includes but not in tweet's attachments - likely a preview/card image
                print(f"[Media Debug] Skipping media {media_key} (not in tweet attachments, no media_keys found)")
        print(f"[Media Debug] Extracted {len(media_list)} media items from includes['media']")

    # Handle dicts with 'media' key
    if isinstance(t, dict) and 'media' in t:
        for m in t['media']:
            if m is None:
                continue
            if isinstance(m, dict):
                media_list.append({
                    'type': m.get('type'),
                    'url': m.get('url', m.get('preview_image_url', '')),
                    'alt_text': m.get('alt_text', '')
                })
                found_media = True

    # Handle Tweepy tweet objects with attachments/media
    #elif hasattr(t, 'attachments') and hasattr(t.attachments, 'media_keys'):
    # Already checked includes above, so skip it here
    elif hasattr(t, 'includes') and 'media' in t.includes:
        for m in t.includes['media']:
            if m is None:
                continue
            media_list.append({
                'type': getattr(m, 'type', ''),
                'url': getattr(m, 'url', getattr(m, 'preview_image_url', '')),
                'alt_text': getattr(m, 'alt_text', '')
            })
            found_media = True

    # Optionally, handle Tweepy objects with direct 'media' attribute
    elif hasattr(t, 'media') and isinstance(t.media, list):
        for m in t.media:
            if m is None:
                continue
            media_list.append({
                'type': getattr(m, 'type', ''),
                'url': getattr(m, 'url', getattr(m, 'preview_image_url', '')),
                'alt_text': getattr(m, 'alt_text', '')
            })
            found_media = True

    # Updated: Check for image URLs in entities.urls with enhanced debug logging and Twitter media pattern detection
    entities = get_attr(t, 'entities', {})
    if entities is None:
        entities = {}
    urls = entities.get('urls', [])
    print(f"[Media Debug] Found {len(urls)} URLs in entities for tweet {get_attr(t, 'id')}")
    for url in urls:
        expanded_url = url.get('expanded_url', '')
        print(f"[Media Debug] Expanded URL: {expanded_url}")
        images_url = url.get('images', []) if 'images' in url else []  # For v2 entities with previews
        if images_url:
            for img in images_url:
                media_list.append({
                    'type': 'photo',
                    'url': img.get('url', expanded_url),
                    'alt_text': ''
                })
                found_media = True
        # Check for Twitter media patterns and common image extensions
        elif 'pbs.twimg.com/media/' in expanded_url or expanded_url.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.webp')):
            media_list.append({
                'type': 'photo',
                'url': expanded_url,
                'alt_text': ''
            })
            found_media = True

    if found_media:
        print(f"[Media Debug] Found {len(media_list)} media items for tweet {get_attr(t, 'id')} (including linked images)")
    else:
        print(f"[Media Debug] No media found for tweet {get_attr(t, 'id')}")

    return media_list

def extract_urls_from_tweet(tweet):
    """Extract non-media URLs from a tweet's entities.
    Returns list of dicts with 'url', 'expanded_url', 'display_url', 'title'.
    Filters out Twitter links (t.co redirects to twitter.com posts).
    """
    urls = []
    entities = get_attr(tweet, 'entities', {})
    if entities is None:
        entities = {}
    
    url_entities = entities.get('urls', [])
    for url_obj in url_entities:
        expanded_url = url_obj.get('expanded_url', '')
        display_url = url_obj.get('display_url', '')
        unwound_url = url_obj.get('unwound_url', expanded_url)  # v2 API provides unwound URL
        title = url_obj.get('title', '')  # v2 API sometimes provides title
        description = url_obj.get('description', '')
        
        # Skip Twitter/X links (quotes, replies, etc.)
        if any(domain in expanded_url.lower() for domain in ['twitter.com/', 'x.com/']):
            continue
        
        # Skip media URLs (already handled by format_media)
        if 'pbs.twimg.com/media/' in expanded_url or expanded_url.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.webp')):
            continue
        
        urls.append({
            'url': url_obj.get('url', ''),  # Shortened t.co link
            'expanded_url': expanded_url,
            'unwound_url': unwound_url,
            'display_url': display_url,
            'title': title,
            'description': description
        })
    
    return urls


def format_urls(ancestor_chain=None):
    """Format URLs from tweets in the conversation thread.
    Similar to format_media but for web links (articles, etc.).
    """
    if not ancestor_chain:
        return ""
    
    all_urls = []
    seen_urls = set()
    
    # Collect URLs from each tweet in the chain
    for entry in ancestor_chain:
        tweet = entry.get("tweet") if isinstance(entry, dict) else entry
        if not tweet:
            continue
        
        tweet_id = get_attr(tweet, "id", "unknown")
        tweet_snippet = get_full_text(tweet)[:50] + "..."
        urls = extract_urls_from_tweet(tweet)
        
        # Deduplicate by expanded URL
        for url_obj in urls:
            expanded = url_obj.get('expanded_url', '')
            if expanded and expanded not in seen_urls:
                seen_urls.add(expanded)
                all_urls.append({
                    'tweet_id': tweet_id,
                    'tweet_snippet': tweet_snippet,
                    **url_obj
                })
        
        # Also check quoted tweets
        for qt in entry.get("quoted_tweets", []):
            qt_urls = extract_urls_from_tweet(qt)
            qt_id = get_attr(qt, "id", "unknown")
            qt_snippet = get_full_text(qt)[:50] + "..."
            
            for url_obj in qt_urls:
                expanded = url_obj.get('expanded_url', '')
                if expanded and expanded not in seen_urls:
                    seen_urls.add(expanded)
                    all_urls.append({
                        'tweet_id': qt_id,
                        'tweet_snippet': qt_snippet,
                        'is_quoted': True,
                        **url_obj
                    })
    
    if not all_urls:
        return ""
    
    out = "\nURLs/Links shared in the conversation:\n"
    for url_info in all_urls:
        quoted_prefix = "[Quoted] " if url_info.get('is_quoted') else ""
        out += f"- {quoted_prefix}From tweet {url_info['tweet_id']} ('{url_info['tweet_snippet']}')\n"
        out += f"  URL: {url_info['unwound_url']}\n"
        if url_info.get('title'):
            out += f"  Title: {url_info['title']}\n"
        if url_info.get('description'):
            out += f"  Description: {url_info['description'][:100]}...\n"
        out += f"  Display: {url_info['display_url']}\n"
    
    return out


def format_media(media_list, ancestor_chain=None):
    if not media_list:
        return ""
    out = "Media attached to tweet(s) in the thread (with associations):\n"

    # If chain provided, group media by tweet for better context
    if ancestor_chain:
        for entry in ancestor_chain:
            tweet_id = get_attr(entry["tweet"], "id", "unknown")
            tweet_snippet = get_full_text(entry["tweet"])[:50] + "..."  # Brief text for context
            entry_media = entry.get("media", [])
            if entry_media:
                out += f"- From tweet {tweet_id} ('{tweet_snippet}'): \n"
                for m in entry_media:
                    out += f"  - Type: {m.get('type', '')}, URL: {m.get('url', '')}, Alt: {m.get('alt_text', '')}\n"

            # Handle quoted tweets in this entry
            for qt in entry.get("quoted_tweets", []):
                qt_id = get_attr(qt, "id", "unknown")
                qt_snippet = get_full_text(qt)[:50] + "..."
                # Assume quoted media is already in entry["media"] (from your recent edit), or extract if needed
                out += f"  - Quoted in {tweet_id}: From tweet {qt_id} ('{qt_snippet}'): (media URLs as above)\n"
    else:
        # Fallback to flat list
        for m in media_list:
            if isinstance(m, dict):
                out += f"- Type: {m.get('type', '')}, URL: {m.get('url', '')}, Alt: {m.get('alt_text', '')}\n"
            else:
                out += f"- Media key: {m}\n"
    return out


import time
import datetime
import tweepy
import os

import tweepy
#import requests
import time
import threading
from openai import OpenAI
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser(description='AutoGrok AI Twitter fact-checking bot')
parser.add_argument('--username', type=str, help='X username of the bot', default='ConSenseAI')
parser.add_argument('--delay', type=float, help='Delay between checks in minutes (e.g., 2)')
parser.add_argument('--dryrun', type=lambda x: x.lower() in ['true', '1', 'yes'], help='Print responses but don\'t tweet them', default=False)
#parser.add_argument('--accuracy', type=int, help="Accuracy score threshold out of 10. Don't reply to tweets scored above this threshold")
parser.add_argument('--fetchthread', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, Try to fetch the rest of the thread for additional context. Warning: API request hungry', default=True)
parser.add_argument('--reply_threshold', type=int, help='Number of times the bot can reply in a thread before skipping further replies (default 5)', default=5)
parser.add_argument('--per_user_threshold', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, enforce reply_threshold per unique user per thread; if False, enforce per-thread total (default True)', default=True)
parser.add_argument('--search_term', type=str, help='If provided, periodically search this term and run the pipeline on matching tweets. Use "auto" to automatically generate relevant search terms after each reflection cycle.', default=None)
parser.add_argument('--search_max_results', type=int, help='Max results to fetch per search (default 10)', default=10)
parser.add_argument('--search_daily_cap', type=int, help='Max automated replies per day from searches increases every "--search_cap_interval_hours" hours(default 5)', default=5)
parser.add_argument('--dedupe_window_hours', type=float, help='Window to consider duplicates (hours, default 24)', default=24.0)
parser.add_argument('--enable_human_approval', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, queue candidate replies for human approval instead of auto-posting', default=False)
parser.add_argument('--search_cap_interval_hours', type=int, help='Number of hours between each increase in search reply cap (default 1)', default=2)
parser.add_argument('--cap_increase_time', type=str, help='Earliest time of day (HH:MM, 24h) to allow cap increases (default 10:00)', default='10:00')
parser.add_argument('--post_interval', type=int, help='Number of bot replies between posting a reflection based on recent threads (default 10)', default=10)
parser.add_argument('--follow_threshold', type=int, help='Minimum number of replies from a user before auto-following them (default 2)', default=2)
parser.add_argument('--check_followed_users', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, periodically check and reply to tweets from followed users (default False)', default=False)
parser.add_argument('--followed_users_max_tweets', type=int, help='Max tweets to check per followed user per cycle (default 5)', default=5)
parser.add_argument('--followed_users_daily_cap', type=int, help='Max automated replies per day from followed users (default 10)', default=10)
parser.add_argument('--followed_users_per_cycle', type=int, help='Max followed users to check per cycle for rotation (default 3)', default=3)
parser.add_argument('--check_community_notes', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, periodically fetch and propose Community Notes (default False)', default=False)
parser.add_argument('--cn_max_results', type=int, help='Max Community Notes eligible posts to process per cycle (default 5)', default=5)
parser.add_argument('--cn_test_mode', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, submit Community Notes in test mode (recommended for development, default True)', default=True)
parser.add_argument('--cn_on_reflection', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, run Community Notes check only on reflection cycle instead of main loop (default True)', default=True)
parser.add_argument('--cn_skip_score_check', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, auto-pass ClaimOpinion validation for Medium and High scores (Low scores are still rejected; default True)', default=True)
parser.add_argument('--cn_verify_helpfulness', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, use adversarial LLM verification to check if note would be rated helpful before submission (default False)', default=False)
parser.add_argument('--cn_max_retries', type=int, help='Max validation retries for Community Notes (total attempts = retries + 1, default 2)', default=2)
parser.add_argument('--cn_smart_reflection', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, run Community Notes checks on their own timer: every 150 min while under the daily writing limit, otherwise when the oldest note from the last 24h ages out. Each check also posts a reflection on recent bot threads (requires --cn_on_reflection True, default False)', default=False)
parser.add_argument('--enable_extended_thinking', type=lambda x: x.lower() in ['true', '1', 'yes'], help='If True, enable Claude extended thinking mode for better reasoning but higher token costs (default False)', default=False)
args = parser.parse_args()  # Will error on unrecognized arguments

# Set username and delay, prompting if not provided
if args.username:
    username = args.username.lower()
if args.delay:
    delay = int(args.delay)  # Convert minutes to seconds
else:
    delay = int(float(input('Delay in minutes between checks: ')))
    
if args.dryrun:
    dryrun=args.dryrun

#if args.accuracy:
#    accuracy_threshold = args.accuracy
#else:
#    accuracy_threshold = 4

if args.reply_threshold:
    reply_threshold = args.reply_threshold
else:
    reply_threshold = 5

# Determine behavior mode
per_user_threshold = bool(args.per_user_threshold)


# File to store the last processed tweet ID
LAST_TWEET_FILE = f'last_tweet_id_{username}.txt'

# Files and prefixes for search feature
SEARCH_LAST_FILE_PREFIX = f'last_search_id_{username}_'
SEARCH_REPLY_COUNT_FILE = f'search_reply_count_{username}.json'
SENT_HASHES_FILE = f'sent_reply_hashes_{username}.json'
APPROVAL_QUEUE_FILE = f'approval_queue_{username}.json'
FOLLOWED_USERS_LAST_CHECK_FILE = f'last_checked_followed_{username}.json'
FOLLOWED_USERS_REPLY_COUNT_FILE = f'followed_reply_count_{username}.json'
FOLLOWED_USERS_ROTATION_FILE = f'followed_rotation_{username}.json'

RESTART_DELAY = 10
backoff_multiplier = 1

# Community Notes files and configuration
COMMUNITY_NOTES_LAST_CHECK_FILE = f'cn_last_check_{username}.txt'
COMMUNITY_NOTES_WRITTEN_FILE = f'cn_written_{username}.json'

def tweet_community_notes_summary(notes_written, posts_not_needing_notes, posts_skipped, posts_failed, log_filename, cn_on_reflection=False, post_interval=None, cn_max_results=None, rating_status_counts=None, wl_metrics=None, posts_found=None, stopped_at_limit=False, cn_smart_reflection=False):
    """
    Tweet a summary of the Community Notes run completion.
    
    Args:
        notes_written: Number of notes successfully written/submitted
        posts_not_needing_notes: Number of posts that didn't need notes
        posts_skipped: Number of posts skipped (already processed)
        posts_failed: Number of failed note generations
        log_filename: Name of the log file
        cn_on_reflection: Whether CN is triggered on reflection cycles
        post_interval: Number of replies between reflections (if cn_on_reflection=True)
        cn_max_results: Number of CN posts processed per cycle (if cn_on_reflection=True)
        rating_status_counts: Dict of Twitter's rating status counts from verification (production mode)
        wl_metrics: Writing limit metrics dict from calculate_writing_limit()
        posts_found: Number of eligible posts X returned for this run
        stopped_at_limit: True if the run stopped because the daily writing limit was reached
        cn_smart_reflection: True if CN checks run on their own timer (see CN_CHECK_INTERVAL_MINUTES)
    """
    try:
        total_processed = notes_written + posts_not_needing_notes + posts_skipped + posts_failed
        
        summary_lines = [
            "📋 Community Notes Run Complete",
            "",
            (f"Posts checked: {total_processed} of {posts_found} eligible" if posts_found is not None
             else f"Processed: {total_processed} posts"),
            f"✅ Notes submitted: {notes_written}",
            f"⏭️  No note needed: {posts_not_needing_notes}",
        ]
        
        # Only include non-zero counts to keep tweet concise
        if posts_skipped > 0:
            summary_lines.append(f"🔄 Already processed: {posts_skipped}")
        if posts_failed > 0:
            summary_lines.append(f"❌ Failed: {posts_failed}")
        if stopped_at_limit:
            summary_lines.append("⏸️ Stopped at the daily writing limit")
        
        # Say when Community Notes checks run
        if cn_on_reflection and cn_smart_reflection and cn_max_results is not None:
            summary_lines.append("")
            summary_lines.append(f"🔄 Checking up to {cn_max_results} posts every {CN_CHECK_INTERVAL_MINUTES} min, or when a daily-limit slot frees up")
        elif cn_on_reflection and post_interval is not None and cn_max_results is not None:
            summary_lines.append("")
            summary_lines.append(f"🔄 Processing {cn_max_results} community notes for every {post_interval} replies")
        
        # Add verification report if available (production mode)
        if rating_status_counts:
            summary_lines.append("")
            summary_lines.append("📊 Verification (last 100):")
            helpful_count = rating_status_counts.get('currently_rated_helpful', 0)
            unhelpful_count = rating_status_counts.get('currently_rated_not_helpful', 0)
            nmr_count = rating_status_counts.get('needs_more_ratings', 0)
            summary_lines.append(f"✅ Helpful: {helpful_count}")
            summary_lines.append(f"❌ Not Helpful: {unhelpful_count}")
            summary_lines.append(f"⏳ Needs More Ratings: {nmr_count}")
            
            # Add writing limit metrics if available
            if wl_metrics:
                summary_lines.append("")
                summary_lines.append(f"Hit Rate: {wl_metrics['HR_R']:.1%} recent, {wl_metrics['HR_L']:.1%} long-term")
                summary_lines.append(f"📝 Writing Limit: {wl_metrics['WL']}/day")
        
        summary_tweet = "\n".join(summary_lines)
        
        print(f"[Community Notes] Posting summary tweet...")
        print(f"  Tweet content: {summary_tweet}")
        
        # Retry logic for network errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                post_client.create_tweet(text=summary_tweet)
                print(f"[Community Notes] Summary tweet posted successfully!")
                break
            except Exception as tweet_error:
                if attempt < max_retries - 1:
                    import time
                    retry_delay = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    print(f"[Community Notes] Error posting summary tweet (attempt {attempt + 1}/{max_retries}): {tweet_error}")
                    print(f"[Community Notes] Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    # Final attempt failed
                    raise
        
    except Exception as e:
        print(f"[Community Notes] Error posting summary tweet: {e}")
        import traceback
        print(f"[Community Notes] Traceback: {traceback.format_exc()}")

# ---------------------------------------------------------------------------
# Community Notes link repair
#
# Notes must only cite pages the bot can actually read. When a cited page is
# blocked (bot protection, paywall), missing (404, dead domain, placeholder URL)
# or unreadable, find a readable page that supports the same claim, confirm the
# page really supports it, and swap only the URL so the note's wording is kept.
# ---------------------------------------------------------------------------
from html.parser import HTMLParser
from urllib.parse import urlparse
import socket

CN_BLOCKED_DOMAINS_FILE = f'cn_blocked_domains_{username}.json'
CN_LINK_REPLACEMENT_ATTEMPTS = 2     # search attempts per unreadable link
CN_BLOCKED_DOMAIN_MIN_COUNT = 2      # blocks seen before a site is avoided
CN_MIN_READABLE_CHARS = 300          # less visible text than this = not readable

# Seeded from a Dec 2026 re-check of sites cited in notes that failed validation:
# each still returned 401/402/403 to the link checker's user agent below.
_CN_BLOCKED_DOMAIN_SEED = [
    'reuters.com', 'apnews.com', 'nytimes.com', 'washingtonpost.com', 'wsj.com',
    'bloomberg.com', 'congress.gov', 'usatoday.com', 'politico.com', 'britannica.com',
    'forbes.com', 'thehill.com', 'timesofisrael.com', 'people.com', 'nysenate.gov',
    'merriam-webster.com', 'help.x.com',
]

# Outlet names a note may use in its wording. If the note names the outlet of a
# link we would swap, a URL-only swap would misattribute the claim, so that link
# is left for the model to rewrite instead.
_CN_OUTLET_NAMES = {
    'apnews.com': ['Associated Press', r'\bAP\b'],
    'reuters.com': ['Reuters'],
    'nytimes.com': ['New York Times', r'\bNYT\b'],
    'washingtonpost.com': ['Washington Post', r'\bWaPo\b'],
    'wsj.com': ['Wall Street Journal', r'\bWSJ\b'],
    'cdc.gov': [r'\bCDC\b', 'Centers for Disease Control'],
    'congress.gov': ['Congress.gov'],
    'census.gov': ['Census Bureau'],
    'bbc.com': [r'\bBBC\b'],
    'bbc.co.uk': [r'\bBBC\b'],
    'usatoday.com': ['USA Today'],
    'theguardian.com': ['Guardian'],
}

# An honest, generic link-checker user agent. Bot protection on many sites (NPR,
# BLS, CDC, Census, Wikipedia, the Guardian) blocks a fake desktop-Chrome user
# agent sent from a script, but allows a client that identifies as a link checker.
_CN_BROWSER_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (compatible; LinkChecker/1.0)',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}
_CN_CHALLENGE_MARKERS = (
    'just a moment...', 'cf-chl', 'challenge-platform', 'captcha', 'datadome',
    'are you a robot', 'verify you are human', 'access denied',
    'enable javascript and cookies', 'attention required', 'request unsuccessful',
)
_CN_PLACEHOLDER_URL = re.compile(r'[=/](?:1234567\d*|0{6,}|x{4,}|placeholder)(?=[/?&#]|$)|://(?:www\.)?example\.(?:com|org)', re.I)
_CN_URL_IN_TEXT = re.compile(r'https?://[^\s<>"]+')
_CN_TRAILING_PUNCT = ".,;:!?)]}\"'"


class _VisibleTextParser(HTMLParser):
    """Collect a page's visible text and title using only the standard library."""
    _SKIP = ('script', 'style', 'noscript', 'svg', 'template', 'head')

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title = [], ''
        self._skip_depth, self._in_title = 0, False

    def handle_starttag(self, tag, attrs):
        if tag == 'title':
            self._in_title = True
        elif tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag == 'title':
            self._in_title = False
        elif tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            data = data.strip()
            if data:
                self.parts.append(data)


def _html_to_text(html_text):
    parser = _VisibleTextParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        pass
    return ' '.join(parser.parts), parser.title.strip()


def _domain_of(url):
    host = (urlparse(url).hostname or '').lower()
    return host[4:] if host.startswith('www.') else host


def _network_is_up():
    """Tell a dead domain apart from this machine having no DNS/network at all."""
    try:
        socket.gethostbyname('www.google.com')
        return True
    except OSError:
        return False


def _classify_link_once(url):
    """One fetch of url. Returns (status, detail, text) with status in
    readable / blocked / missing / temporary. text is None for PDFs."""
    try:
        response = requests.get(url, timeout=15, allow_redirects=True, headers=_CN_BROWSER_HEADERS, stream=True)
    except requests.exceptions.Timeout:
        return 'temporary', 'timed out', ''
    except requests.exceptions.ConnectionError as e:
        message = str(e)
        if any(s in message for s in ('NameResolution', 'Name or service not known', 'getaddrinfo failed', 'nodename nor servname')):
            if _network_is_up():
                return 'missing', 'domain does not exist', ''
            return 'temporary', 'no network connection', ''
        return 'temporary', f'connection error ({type(e).__name__})', ''
    except requests.RequestException as e:
        return 'missing', f'invalid URL ({type(e).__name__})', ''

    try:
        code = response.status_code
        content_type = response.headers.get('content-type', '').lower()
        body = b''
        if code == 200:
            for chunk in response.iter_content(65536):
                body += chunk
                if len(body) > 3_000_000:
                    break
        encoding = response.encoding or 'utf-8'
    except requests.RequestException as e:
        return 'temporary', f'download failed ({type(e).__name__})', ''
    finally:
        response.close()

    if code in (404, 410):
        return 'missing', f'HTTP {code}, page not found', ''
    if code in (202, 401, 402, 403, 407, 429, 451, 999):
        return 'blocked', f'HTTP {code}, bot protection or paywall', ''
    if code >= 500:
        return 'temporary', f'HTTP {code}, server error', ''
    if code != 200:
        return 'missing', f'HTTP {code}', ''

    if 'pdf' in content_type or body[:5] == b'%PDF-':
        return 'readable', 'PDF document', None

    page = body.decode(encoding, errors='replace')
    if 'html' in content_type or '<html' in page[:2000].lower():
        visible, title = _html_to_text(page)
    else:
        visible, title = page, ''
    head = (title + ' ' + visible[:3000]).lower()
    if len(visible) < 5000 and any(marker in head for marker in _CN_CHALLENGE_MARKERS):
        return 'blocked', 'bot-check page instead of content', ''
    if len(visible) < CN_MIN_READABLE_CHARS:
        return 'blocked', f'almost no readable text ({len(visible)} chars)', ''
    return 'readable', f'{len(visible)} chars of text', visible


def check_link_readable(url):
    """Classify a cited URL. Temporary failures are retried once and then count as blocked."""
    url = url.rstrip(_CN_TRAILING_PUNCT)
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    if _CN_PLACEHOLDER_URL.search(url):
        return {'url': url, 'status': 'missing', 'detail': 'placeholder URL, not a real page', 'text': ''}
    if is_satire_account_link(url):
        # X pages can't be read, so confirm a cited post through the API instead: models can invent post ids.
        status_id = re.search(r'/status(?:es)?/(\d+)', url)
        if status_id:
            try:
                found = read_client.get_tweet(status_id.group(1), tweet_fields=['author_id'])
                author = str(getattr(getattr(found, 'data', None), 'author_id', '') or '')
            except Exception as e:
                return {'url': url, 'status': 'blocked', 'detail': f'could not confirm the post exists ({type(e).__name__})', 'text': ''}
            if not satire_handle(author):
                return {'url': url, 'status': 'missing', 'detail': 'no such post by the satire account', 'text': ''}
        return {'url': url, 'status': 'readable', 'detail': 'satire account\'s own post, allowed as its source', 'text': ''}
    status, detail, text = _classify_link_once(url)
    if status == 'temporary':
        time.sleep(3)
        status, detail, text = _classify_link_once(url)
        if status == 'temporary':
            status, detail = 'blocked', f'{detail} (twice)'
    return {'url': url, 'status': status, 'detail': detail, 'text': text}


def load_blocked_domains():
    data = _load_json_file(CN_BLOCKED_DOMAINS_FILE, None)
    if not isinstance(data, dict):
        data = {d: {'count': CN_BLOCKED_DOMAIN_MIN_COUNT, 'last': 'seed'} for d in _CN_BLOCKED_DOMAIN_SEED}
        _save_json_file(CN_BLOCKED_DOMAINS_FILE, data)
    return data


def _matching_blocked_entry(domain, data):
    for known in data:
        if domain == known or domain.endswith('.' + known):
            return known
    return None


def is_known_blocked_domain(domain, data=None):
    data = data if data is not None else load_blocked_domains()
    known = _matching_blocked_entry(domain, data)
    return bool(known) and data[known].get('count', 0) >= CN_BLOCKED_DOMAIN_MIN_COUNT


def record_link_result(url, status):
    """Learn which sites block the checker; forget a site once one of its pages reads fine."""
    if status not in ('blocked', 'readable'):
        return
    domain = _domain_of(url)
    if not domain:
        return
    data = load_blocked_domains()
    if status == 'blocked':
        entry = data.setdefault(domain, {'count': 0})
        entry['count'] = entry.get('count', 0) + 1
        entry['last'] = datetime.datetime.now().isoformat(timespec='seconds')
    else:
        known = _matching_blocked_entry(domain, data)
        if known is None:
            return
        del data[known]
    _save_json_file(CN_BLOCKED_DOMAINS_FILE, data)


def blocked_domains_hint(limit=25):
    """Comma-separated list of sites to avoid citing, most-blocked first."""
    data = load_blocked_domains()
    avoid = [d for d, v in data.items() if v.get('count', 0) >= CN_BLOCKED_DOMAIN_MIN_COUNT]
    avoid.sort(key=lambda d: -data[d].get('count', 0))
    return ', '.join(avoid[:limit])


def _note_names_outlet(note_text, url):
    """True if the note's wording names the outlet behind url (e.g. 'Reuters reports...')."""
    domain = _domain_of(url)
    text = _CN_URL_IN_TEXT.sub(' ', note_text)
    for known, names in _CN_OUTLET_NAMES.items():
        if domain == known or domain.endswith('.' + known):
            for name in names:
                if name.startswith(r'\b'):
                    if re.search(name, text):
                        return True
                elif name.lower() in text.lower():
                    return True
    return False


def _relevant_excerpt(page_text, claim, max_chars=12000):
    """The page's passages that share the most words with the claim, in page order."""
    if len(page_text) <= max_chars:
        return page_text
    words = {w for w in re.findall(r'[a-z0-9]{4,}', claim.lower())}
    chunks = [page_text[i:i + 1000] for i in range(0, len(page_text), 1000)]
    scored = sorted(range(len(chunks)), key=lambda i: -sum(w in chunks[i].lower() for w in words))
    keep = sorted(scored[:max_chars // 1000])
    return '\n...\n'.join(chunks[i] for i in keep)


def _search_for_sources(note_text, bad_url, reason, rejected, api, log_to_file):
    """Ask a web-search-capable model for other pages supporting the same claim.
    Returns (claim, [candidate urls])."""
    avoid = blocked_domains_hint(40)
    rejected_text = ''
    if rejected:
        rejected_text = '\nAlready tried and rejected (do not suggest these again):\n' + '\n'.join(
            f'- {u}: {why}' for u, why in rejected.items())
    prompt = (
        'A Community Note cites a source that our system cannot read, so it must be replaced '
        'with a different source that supports the same claim.\n\n'
        f'Note text:\n"""\n{note_text}\n"""\n\n'
        f'Citation to replace: {bad_url}\nWhy it cannot be used: {reason}\n\n'
        '1. Identify the specific claim in the note that this citation supports.\n'
        '2. Use web search to find up to 3 other direct article, report, or data pages that state this claim. '
        'Prefer primary sources (official data, court records, agency releases).\n'
        f'3. Do not use these sites, which block automated readers: {avoid}.\n'
        '4. Do not suggest search pages, homepages, PDFs, or the same page at another address.\n'
        f'{rejected_text}\n\n'
        'Reply in exactly this format and nothing else:\n'
        'CLAIM: <the claim, one sentence>\nURL: <candidate 1>\nURL: <candidate 2>\nURL: <candidate 3>'
    )
    xai_lower, _, _, anthropic_client = _get_llm_clients()
    if api == 'anthropic':
        response = anthropic_client.messages.create(
            model='claude-haiku-4-5',
            max_tokens=1024,
            tools=[{'type': 'web_search_20250305', 'name': 'web_search', 'max_uses': 3}],
            messages=[{'role': 'user', 'content': prompt}],
        )
        reply = '\n'.join(b.text for b in response.content if getattr(b, 'type', '') == 'text')
        model_name = 'claude-haiku-4-5'
    else:
        chat = xai_lower.chat.create(model='grok-4.3', tools=[web_search()], reasoning_effort='low')
        chat.append(user(prompt))
        reply = chat.sample().content
        model_name = 'grok-4.3'

    claim_match = re.search(r'CLAIM:\s*(.+)', reply)
    claim = claim_match.group(1).strip() if claim_match else _CN_URL_IN_TEXT.sub('', note_text).strip()
    candidates = []
    for line in reply.splitlines():
        if line.strip().upper().startswith('URL:'):
            for found in _CN_URL_IN_TEXT.findall(line):
                found = found.rstrip(_CN_TRAILING_PUNCT)
                if found not in candidates:
                    candidates.append(found)
    log_to_file(f"LINK SEARCH ({model_name}): claim: {claim} | candidates: {candidates or 'none'}")
    return claim, candidates[:3]


def _page_supports_claim(claim, note_text, page_text, url):
    """Have a cheap model confirm, from the page's own text, that it supports the claim."""
    excerpt = _relevant_excerpt(page_text, claim)
    prompt = (
        'You are checking a citation for a Community Note.\n\n'
        f'Claim the citation must support:\n{claim}\n\n'
        f'Full note, for context:\n{note_text}\n\n'
        f'Text extracted from {url}:\n"""\n{excerpt}\n"""\n\n'
        'Does this page clearly state or directly support the claim? Paraphrase is fine, '
        'but a page that is only about the same topic is not enough.\n'
        'Answer with exactly one line: "SUPPORTS: yes - <short reason>" or "SUPPORTS: no - <short reason>"'
    )
    anthropic_client = _get_llm_clients()[3]
    response = anthropic_client.messages.create(
        model='claude-haiku-4-5', max_tokens=200,
        messages=[{'role': 'user', 'content': prompt}],
    )
    answer = ' '.join(b.text for b in response.content if getattr(b, 'type', '') == 'text').strip()
    return answer.lower().startswith('supports: yes'), answer


def _find_readable_replacement(note_text, bad_url, reason, log_to_file):
    """Up to CN_LINK_REPLACEMENT_ATTEMPTS searches (Claude, then Grok) for a readable page
    that supports the same claim. Returns the replacement URL or None."""
    rejected = {bad_url: reason}
    blocked = load_blocked_domains()
    apis = ['anthropic', 'xai']
    for attempt in range(CN_LINK_REPLACEMENT_ATTEMPTS):
        api = apis[attempt % len(apis)]
        try:
            claim, candidates = _search_for_sources(note_text, bad_url, reason, rejected, api, log_to_file)
        except Exception as e:
            log_to_file(f"LINK SEARCH ERROR (attempt {attempt + 1}, {api}): {e}")
            continue
        for candidate in candidates:
            if candidate in rejected:
                continue
            if candidate.lower().split('?')[0].endswith('.pdf'):
                rejected[candidate] = 'PDF, its text cannot be checked against the claim'
                continue
            if is_known_blocked_domain(_domain_of(candidate), blocked):
                rejected[candidate] = 'site blocks automated readers'
                continue
            result = check_link_readable(candidate)
            record_link_result(candidate, result['status'])
            if result['status'] != 'readable' or not result['text']:
                why = result['detail'] if result['status'] != 'readable' else 'PDF, its text cannot be checked against the claim'
                rejected[candidate] = f"{result['status']}: {why}"
                log_to_file(f"LINK CANDIDATE REJECTED: {candidate} ({rejected[candidate]})")
                continue
            try:
                supports, verdict = _page_supports_claim(claim, note_text, result['text'], result['url'])
            except Exception as e:
                rejected[candidate] = f'support check failed: {e}'
                log_to_file(f"LINK CANDIDATE REJECTED: {candidate} (support check error: {e})")
                continue
            if supports:
                log_to_file(f"LINK CANDIDATE ACCEPTED: {candidate} ({verdict})")
                return result['url']
            rejected[candidate] = f'does not support the claim ({verdict})'
            log_to_file(f"LINK CANDIDATE REJECTED: {candidate} ({verdict})")
    return None


def _remove_url_from_note(note_text, url):
    text = note_text.replace(url, '', 1)
    text = re.sub(r'\(\s*\)|\[\s*\]', '', text)
    text = re.sub(r'(?i)\b(sources?|via|see)\s*:?\s*(?=$|\n)', '', text)
    text = re.sub(r'[ \t]+([.,;:])', r'\1', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def repair_note_links(note_text, log_to_file):
    """Check every link in a note; replace or drop those the bot can't read.

    Returns (new_note_text, summary, unfixed) where unfixed maps each link that
    is still unreadable to the reason, for the model's revision feedback.
    """
    urls = []
    for raw in _CN_URL_IN_TEXT.findall(note_text):
        url = raw.rstrip(_CN_TRAILING_PUNCT)
        if url not in urls:
            urls.append(url)
    if not urls:
        return note_text, 'no links', {}

    results = {}
    for url in urls:
        result = check_link_readable(url)
        results[url] = result
        if not is_satire_account_link(url):  # don't let these clear x.com from the blocked list
            record_link_result(url, result['status'])
        log_to_file(f"LINK CHECK: {result['status'].upper()} - {url} ({result['detail']})")

    bad = [u for u in urls if results[u]['status'] != 'readable']
    if not bad:
        summary = f'all {len(urls)} links readable'
        log_to_file(f"LINK REPAIR: {summary}")
        return note_text, summary, {}

    new_text = note_text
    replaced, unfixed = 0, {}
    readable_count = len(urls) - len(bad)
    for url in bad:
        reason = f"{results[url]['status']}: {results[url]['detail']}"
        if _note_names_outlet(new_text, url):
            # A URL-only swap would leave the outlet's name attached to another source
            log_to_file(f"LINK NOT SWAPPED: {url} - the note names this outlet, so the wording must change too")
            unfixed[url] = f"{reason}; the note names this outlet, so rewrite that attribution for the new source"
            continue
        new_url = _find_readable_replacement(new_text, url, reason, log_to_file)
        if new_url:
            new_text = new_text.replace(url, new_url, 1)
            replaced += 1
            readable_count += 1
            log_to_file(f"LINK REPLACED: {url} -> {new_url}")
        else:
            unfixed[url] = reason

    dropped = 0
    for url in list(unfixed):
        if readable_count > 0 and not _note_names_outlet(new_text, url):
            new_text = _remove_url_from_note(new_text, url)
            dropped += 1
            del unfixed[url]
            log_to_file(f"LINK DROPPED: {url} (no readable replacement found; the note still has a readable source)")
        else:
            log_to_file(f"LINK UNFIXED: {url} ({unfixed[url]})")

    summary = (f"{len(urls)} links: {len(urls) - len(bad)} readable, {replaced} replaced, "
               f"{dropped} dropped, {len(unfixed)} unfixed")
    log_to_file(f"LINK REPAIR: {summary}")
    return new_text, summary, unfixed


def verify_note_helpfulness_adversarial(note_text, post_text, context, username, log_to_file):
    """
    Use the full fact_check module adversarially to verify if a proposed Community Note
    would be considered helpful or unhelpful by users.
    
    Args:
        note_text: The proposed Community Note text
        post_text: The original post/tweet being noted
        context: Full conversation context
        username: Bot username for accessing historical notes
        log_to_file: Logging function
    
    Returns:
        dict: {
            'is_helpful': bool,
            'rating_category': str ('currently_rated_helpful' or 'currently_rated_not_helpful'),
            'reasoning': str,
            'improvement_suggestions': str (only if unhelpful),
            'improved_note': str (only if unhelpful and improvement attempted)
        }
    """
    print(f"\n{'='*80}")
    print("[CN Verification] Starting adversarial helpfulness verification")
    print(f"{'='*80}\n")
    log_to_file("=" * 80)
    log_to_file("ADVERSARIAL HELPFULNESS VERIFICATION")
    log_to_file("=" * 80)
    
    # Load historical notes from cn_written file
    cn_written_file = f'cn_written_{username}.json'
    historical_notes = {}
    helpful_examples = []
    unhelpful_examples = []
    
    try:
        if os.path.exists(cn_written_file):
            with open(cn_written_file, 'r') as f:
                historical_notes = json.load(f)
            
            # Extract notes with Twitter-assigned rating status
            notes_with_ratings = []
            for post_id, note_data in historical_notes.items():
                if isinstance(note_data, dict) and 'twitter_rating_status' in note_data:
                    notes_with_ratings.append((post_id, note_data))
            
            # Sort by timestamp (most recent first), then scan the full history to
            # collect the 5 most recent examples of each rating category.
            notes_with_ratings.sort(key=lambda x: x[1].get('timestamp', ''), reverse=True)
            
            # Categorize as helpful or unhelpful, scanning as deep as needed
            for post_id, note_data in notes_with_ratings:
                if len(helpful_examples) >= 5 and len(unhelpful_examples) >= 5:
                    break
                rating_status = note_data.get('twitter_rating_status', '')
                note_content = note_data.get('note', '')
                original_post = note_data.get('post_text', '')
                
                # Only count notes with explicit Twitter ratings (not "needs_more_ratings")
                # Helpful: currently_rated_helpful
                # Unhelpful: currently_rated_not_helpful
                if rating_status == 'currently_rated_helpful' and len(helpful_examples) < 5:
                    helpful_examples.append({
                        'post': original_post[:200] + '...' if len(original_post) > 200 else original_post,
                        'note': note_content,
                        'rating': rating_status
                    })
                elif rating_status == 'currently_rated_not_helpful' and len(unhelpful_examples) < 5:
                    unhelpful_examples.append({
                        'post': original_post[:200] + '...' if len(original_post) > 200 else original_post,
                        'note': note_content,
                        'rating': rating_status
                    })
            
            log_to_file(f"Loaded {len(helpful_examples)} helpful and {len(unhelpful_examples)} unhelpful examples from history (scanned {len(notes_with_ratings)} rated notes total)")
            print(f"[CN Verification] Historical examples: {len(helpful_examples)} helpful, {len(unhelpful_examples)} unhelpful")
    
    except Exception as e:
        log_to_file(f"Warning loading historical notes: {e}")
        print(f"[CN Verification] Warning: Could not load historical notes - {e}")
    
    # Community Notes helpfulness criteria - EXACT checkboxes from Twitter/X rating interface
    helpful_criteria = """
    When users rate a Community Note as HELPFUL, they select from these reasons:
    ✓ Cites high-quality sources
    ✓ Easy to understand
    ✓ Directly addresses the posts claim
    ✓ Provides important context
    ✓ Neutral or unbiased language
    
    """
    
    unhelpful_criteria = """
    When users rate a Community Note as NOT HELPFUL, they select from these reasons:
    ✗ Sources not inclueded or unreliable 
    ✗ Sources do not support note
    ✗ Incorrect information
    ✗ Opinion or speculation
    ✗ Typos or unclear language
    ✗ Misses key points or irrelevant
    ✗ Argumentative or biased language
    ✗ Harrasment or abuse
    """
    
    # Build verification prompt with examples
    satire_text = satire_account_instructions(context, 'note')
    satire_line = (
        f"\nNOTE ON THE AUTHOR:{satire_text}\n(A playful, in-character note is intended here, and raters have marked such notes helpful on this account: judge it against that style, and do not mark it down or rate it not_needed just for being playful or for the post being satire.)\n"
        if satire_text else ""
    )
    verification_prompt = f"""You are evaluating whether a proposed Community Note would be rated as HELPFUL or UNHELPFUL by Twitter/X users.

ORIGINAL POST:
{post_text}
{satire_line}
PROPOSED COMMUNITY NOTE:
{note_text}

HELPFULNESS CRITERIA:
{helpful_criteria}

UNHELPFULNESS CRITERIA:
{unhelpful_criteria}
"""
    
    # Add historical examples if available
    if helpful_examples:
        verification_prompt += "\n--- EXAMPLES OF HELPFUL NOTES (from verified history) ---\n"
        for i, ex in enumerate(helpful_examples[:5], 1):
            verification_prompt += f"\nExample {i} [{ex['rating']}]:\n"
            verification_prompt += f"Post: {ex['post']}\n"
            verification_prompt += f"Note: {ex['note']}\n"
    
    if unhelpful_examples:
        verification_prompt += "\n--- EXAMPLES OF UNHELPFUL NOTES (from verified history) ---\n"
        for i, ex in enumerate(unhelpful_examples[:5], 1):
            verification_prompt += f"\nExample {i} [{ex['rating']}]:\n"
            verification_prompt += f"Post: {ex['post']}\n"
            verification_prompt += f"Note: {ex['note']}\n"
    
    verification_prompt += """

TASK:
1. Reason through why the examples provided (if any) belong in their various categories. Consider what users may have selected.
2. Determine if the proposed note would be rated as currently_rated_helpful, currently_rated_not_helpful, not_needed, or not_misleading based on the criteria:
   - Use 'not_needed' if the post doesn't actually need a Community Note (e.g., already correct, no misleading claims, satire/opinion clearly marked, etc.)
   - Use 'not_misleading' if the note largely confirms the accuracy of the post.
   - Do *not* rate notes 'currently_rated_helpful' on video or image posts unless you can independently confirm the note directly addresses the content of the image or video.
   - IMPORTANT: Avoid submitting 'currently_rated_helpful' if users might disagree. If there are any significant improvements to be made, rate the note 'not_helpful' and suggest the improvements.
3. Provide your reasoning based on the criteria and examples above - particularly why it would not be grouped with examples in the other category
4. If unhelpful, suggest specific improvements to make it helpful

MANDATORY OUTPUT FORMAT (you MUST follow this exact format):

EXAMPLE REASONING:
[State why you believe each example given fits in its given category]

RATING:
[currently_rated_helpful OR currently_rated_not_helpful OR not_needed OR not_misleading]

REASONING:
[Your detailed analysis of why the note fits the chosen rating]

IMPROVEMENTS:
[If unhelpful, specific suggestions to fix it; if helpful or not_needed, write "N/A"]
"""
    
    # Use fact_check module to run adversarial evaluation
    # This calls the same LLM pipeline used for note generation
    log_to_file("Running adversarial evaluation using fact_check module...")
    print("[CN Verification] Querying LLMs for helpfulness evaluation...")
    
    # Create verification context with custom instructions
    verification_context = {
        'ancestor_chain': context.get('ancestor_chain', []),
        'thread_tweets': context.get('thread_tweets', []),
        'bot_replies_in_thread': [],
        'media': context.get('media', []),
        'reply_target_id': None,
        'mention_full_text': f"PROPOSED COMMUNITY NOTE:\n{note_text}",
        'context_instructions': verification_prompt  # Pass verification prompt as instructions
    }
    
    # Generate verification verdict using fact_check
    # Set generate_only=True to get text response without posting
    try:
        # Call fact_check with the post as tweet_text and verification prompt in context
        log_to_file("Calling fact_check() for adversarial verification...")
        verdict = fact_check(
            tweet_text=post_text,  # The original post being fact-checked
            tweet_id=f"cn_verify_{int(time.time())}",
            context=verification_context,
            generate_only=True,
            verbose=True,  # Enable logging to see what's happening
            enable_extended_thinking=args.enable_extended_thinking
        )
        
        # Check if verdict is None or empty
        if not verdict or not isinstance(verdict, str):
            log_to_file(f"ERROR: fact_check returned invalid verdict: {type(verdict)} = {repr(verdict)}")
            return {
                'is_helpful': None,
                'rating_category': 'unknown',
                'reasoning': f'fact_check returned {type(verdict).__name__} instead of string',
                'improvement_suggestions': None
            }
        
        # Parse the verdict
        rating_category = None
        reasoning = ""
        improvements = ""
        example_reasoning = ""
        
        # Log the raw verdict for debugging
        log_to_file(f"Raw verification verdict ({len(verdict)} chars):")
        log_to_file(verdict[:500] + ('...' if len(verdict) > 500 else ''))
        
        # Strip model attribution lines BEFORE parsing
        lines = verdict.split('\n')
        filtered_lines = []
        for line in lines:
            # Skip attribution lines
            if line.strip().startswith('Generated by:') or line.strip().startswith('Combined by:'):
                continue
            filtered_lines.append(line)
        
        # Extract RATING, REASONING, and IMPROVEMENTS from filtered verdict
        current_section = None
        
        for line in filtered_lines:
            line = line.strip()
            if not line:  # Skip empty lines unless accumulating in a section
                continue
                
            line_upper = line.upper()
            
            if line_upper.startswith('EXAMPLE REASONING:'):
                current_section = 'example_reasoning'
                # Case-insensitive extraction
                remainder = line[len('EXAMPLE REASONING:'):].strip()
                if remainder:
                    example_reasoning = remainder
                else:
                    example_reasoning = ""  # Will accumulate from next lines
            elif line_upper.startswith('RATING:'):
                # Case-insensitive extraction
                rating_text = line[len('RATING:'):].strip()
                if rating_text:
                    # Rating on same line
                    if 'not_needed' in rating_text.lower():
                        rating_category = 'not_needed'
                    elif 'not_misleading' in rating_text.lower():
                        rating_category = 'not_misleading'
                    elif 'currently_rated_helpful' in rating_text.lower():
                        rating_category = 'currently_rated_helpful'
                    elif 'currently_rated_not_helpful' in rating_text.lower():
                        rating_category = 'currently_rated_not_helpful'
                current_section = 'rating'
            elif line_upper.startswith('REASONING:'):
                current_section = 'reasoning'
                # Case-insensitive extraction
                remainder = line[len('REASONING:'):].strip()
                if remainder:
                    reasoning = remainder
                else:
                    reasoning = ""
            elif line_upper.startswith('IMPROVEMENTS:'):
                current_section = 'improvements'
                # Case-insensitive extraction
                remainder = line[len('IMPROVEMENTS:'):].strip()
                if remainder:
                    improvements = remainder
                else:
                    improvements = ""
            elif current_section == 'rating' and rating_category is None:
                # Rating on next line after "RATING:"
                if 'not_needed' in line.lower():
                    rating_category = 'not_needed'
                elif 'not_misleading' in line.lower():
                    rating_category = 'not_misleading'
                elif 'currently_rated_helpful' in line.lower():
                    rating_category = 'currently_rated_helpful'
                elif 'currently_rated_not_helpful' in line.lower():
                    rating_category = 'currently_rated_not_helpful'
            elif current_section == 'example_reasoning' and line:
                if example_reasoning:
                    example_reasoning += " " + line
                else:
                    example_reasoning = line
            elif current_section == 'reasoning' and line:
                if reasoning:
                    reasoning += " " + line
                else:
                    reasoning = line
            elif current_section == 'improvements' and line:
                if improvements:
                    improvements += " " + line
                else:
                    improvements = line
        
        # Check if rating was successfully extracted
        if rating_category is None:
            log_to_file("WARNING: Could not extract RATING from verdict - models did not follow required format")
            log_to_file(f"Full verdict for debugging: {verdict}")
            log_to_file(f"Filtered lines parsed: {filtered_lines[:10]}")
            log_to_file(f"Found sections - Example Reasoning: {bool(example_reasoning)}, Rating: {rating_category}, Reasoning: {bool(reasoning)}, Improvements: {bool(improvements)}")
            # Return inconclusive result
            return {
                'is_helpful': None,
                'rating_category': 'unknown',
                'reasoning': 'LLM did not provide rating in required format',
                'improvement_suggestions': None
            }
        
        # Determine helpfulness (only if we have a valid rating)
        is_helpful = rating_category == 'currently_rated_helpful'
        is_not_needed = rating_category == 'not_needed'
        is_not_misleading = rating_category == 'not_misleading'
        
        log_to_file(f"Verification Result: {rating_category}")
        log_to_file(f"Reasoning: {reasoning}")
        if not is_helpful and not is_not_needed and not is_not_misleading:
            log_to_file(f"Improvement Suggestions: {improvements}")
        
        print(f"[CN Verification] Result: {rating_category}")
        print(f"[CN Verification] Helpful: {is_helpful}, Not Needed: {is_not_needed}, Not Misleading: {is_not_misleading}")
        
        result = {
            'is_helpful': is_helpful,
            'is_not_needed': is_not_needed,
            'is_not_misleading': is_not_misleading,
            'rating_category': rating_category or 'unknown',
            'reasoning': reasoning,
            'improvement_suggestions': improvements if not is_helpful and not is_not_needed and not is_not_misleading else None
        }
        
        # If unhelpful (but not 'not_needed' or 'not_misleading'), attempt to generate improved note
        if not is_helpful and not is_not_needed and not is_not_misleading and improvements and improvements.lower() != 'n/a':
            print("[CN Verification] Note rated unhelpful - attempting to generate improved version...")
            log_to_file("Generating improved note based on feedback...")
            
            improvement_prompt = f"""The following Community Note was evaluated and found to be unhelpful.

ORIGINAL POST:
{post_text}
{satire_line}
CURRENT NOTE (rated unhelpful):
{note_text}

EVALUATION REASONING:
{reasoning}

SPECIFIC IMPROVEMENT FEEDBACK:
{improvements}

TASK: Rewrite the Community Note to address all the feedback above. Make it neutral, fact-based, well-sourced, and helpful to readers.

MANDATORY OUTPUT FORMAT:

REASONING:
[Your analysis of how you're addressing the feedback and improving the note]

NOTE:
[The improved community note text - MUST be under 280 characters minus one character per source URL]

CLASSIFICATION:
[Either 'not_misleading' or 'misinformed_or_potentially_misleading']
"""
            
            try:
                # Use a separate context: verification_context carries the reviewer's
                # instructions and the note as the 'mention', which would override this prompt.
                improvement_context = dict(verification_context)
                improvement_context['mention_full_text'] = improvement_prompt
                improvement_context['context_instructions'] = ''
                improved_note = fact_check(
                    tweet_text=improvement_prompt,
                    tweet_id=f"cn_improve_{int(time.time())}",
                    context=improvement_context,
                    generate_only=True,
                    verbose=False,
                    enable_extended_thinking=args.enable_extended_thinking
                )
                
                # Parse the improved note using the same parsing logic as the main note
                improved_lines = improved_note.split('\n')
                
                # Remove attribution lines
                improved_filtered = [line for line in improved_lines if not (line.strip().startswith('Generated by:') or line.strip().startswith('Combined by:'))]
                
                # Parse sections from the mandatory format
                current_section = None
                section_lines = {'reasoning': [], 'note': [], 'classification': []}
                
                for line in improved_filtered:
                    line_stripped = line.strip()
                    if line_stripped.upper().startswith('REASONING:'):
                        current_section = 'reasoning'
                        remainder = line_stripped[10:].strip()
                        if remainder:
                            section_lines['reasoning'].append(remainder)
                    elif line_stripped.upper().startswith('NOTE:'):
                        current_section = 'note'
                        remainder = line_stripped[5:].strip()
                        if remainder:
                            section_lines['note'].append(remainder)
                    elif line_stripped.upper().startswith('CLASSIFICATION:'):
                        current_section = 'classification'
                        remainder = line_stripped[15:].strip()
                        if remainder:
                            section_lines['classification'].append(remainder)
                    elif current_section and line_stripped:
                        section_lines[current_section].append(line_stripped)
                
                clean_improved = ' '.join(section_lines['note']).strip()
                
                if clean_improved:
                    result['improved_note'] = clean_improved
                    log_to_file(f"Improved note generated ({len(clean_improved)} chars): {clean_improved}")
                    print(f"[CN Verification] Generated improved note")
                else:
                    log_to_file("WARNING: Could not parse NOTE section from improved note")
                    print(f"[CN Verification] Could not parse improved note format")
                
            except Exception as improve_error:
                log_to_file(f"Error generating improved note: {improve_error}")
                print(f"[CN Verification] Could not generate improved note: {improve_error}")
        
        log_to_file("=" * 80)
        return result
        
    except Exception as e:
        log_to_file(f"Error during adversarial verification: {e}")
        print(f"[CN Verification] Error: {e}")
        import traceback
        log_to_file(traceback.format_exc())
        
        # Return inconclusive result on error
        return {
            'is_helpful': None,
            'rating_category': 'verification_failed',
            'reasoning': f'Verification failed due to error: {str(e)}',
            'improvement_suggestions': None
        }

def fetch_and_process_community_notes(user_id=None, max_results=5, test_mode=True, post_client=None):
    """
    Fetch posts eligible for Community Notes and propose notes using ConSenseAI's fact-checking pipeline.
    
    Args:
        user_id: Bot user ID (for checking if we've already written notes)
        max_results: Maximum number of posts to fetch (default 5)
        test_mode: If True, submit notes in test mode (default True, recommended for development)
        post_client: Tweepy client for posting verification report tweet (optional)
    
    Returns:
        int: Number of notes written
    """
    global backoff_multiplier
    
    # Initialize log file for this run
    log_filename = f"cn_notes_log_{username}.txt"
    run_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def log_to_file(message):
        """Append message to CN log file with timestamp"""
        try:
            with open(log_filename, 'a', encoding='utf-8') as f:
                f.write(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
        except Exception as e:
            print(f"[Community Notes] Error writing to log file: {e}")
    
    log_to_file("=" * 80)
    log_to_file(f"COMMUNITY NOTES RUN STARTED (test_mode={test_mode}, max_results={max_results})")
    log_to_file("=" * 80)
    
    print(f"[Community Notes] Fetching up to {max_results} posts eligible for notes (test_mode={test_mode})")
    print(f"[Community Notes] Logging to {log_filename}")
    
    try:
        # Use Twitter API v2 to fetch posts eligible for Community Notes
        # This endpoint supports OAuth 1.0a User Context (existing bot tokens)
        from requests_oauthlib import OAuth1Session
        import requests
        import time
        
        # Use separate keys for Community Notes project (must be from a project with CN API access)
        # Check if CN-specific keys exist, otherwise fall back to main keys
        cn_api_key = keys.get('CN_XAPI_key') or keys.get('XAPI_key')
        cn_api_secret = keys.get('CN_XAPI_secret') or keys.get('XAPI_secret')
        cn_access_token = keys.get('CN_access_token') or keys.get('access_token')
        cn_access_secret = keys.get('CN_access_token_secret') or keys.get('access_token_secret')
        
        if not keys.get('CN_XAPI_key'):
            print("[Community Notes] WARNING: Using main project keys. For Community Notes to work, you need keys from a project with Community Notes API access.")
            print("[Community Notes] Add to keys.txt: CN_XAPI_key, CN_XAPI_secret, CN_access_token, CN_access_token_secret")
        
        print("[Community Notes] Using OAuth 1.0a authentication")
        oauth = OAuth1Session(
            client_key=cn_api_key,
            client_secret=cn_api_secret,
            resource_owner_key=cn_access_token,
            resource_owner_secret=cn_access_secret
        )
        
        params = {
            "test_mode": str(test_mode).lower(),
            "max_results": max_results,
            "tweet.fields": "author_id,created_at,referenced_tweets,attachments,entities,conversation_id,suggested_source_links,suggested_source_links_with_counts,note_tweet",
            "expansions": "attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys",
            "media.fields": "media_key,type,url,preview_image_url,alt_text,height,width"
        }
        
        endpoint_url = "https://api.twitter.com/2/notes/search/posts_eligible_for_notes"
        response = oauth.get(endpoint_url, params=params)
        
        if response.status_code == 200:
            resp = response.json()
            
            if not resp or not resp.get('data'):
                print("[Community Notes] No eligible posts found")
                log_to_file("No eligible posts found")
                return 0
            else:
                log_to_file(f"Fetched {len(resp['data'])} eligible posts")
        else:
            error_msg = f"HTTP {response.status_code}: {response.text}"
            if response.status_code == 403:
                print(f"[Community Notes] Access denied - account may not have Community Notes API access enabled: {error_msg}")
            elif response.status_code == 404:
                print(f"[Community Notes] Endpoint not found - Community Notes API may not be available: {error_msg}")
            else:
                print(f"[Community Notes] API error: {error_msg}")
                backoff_multiplier += 1
            return 0
            
    except tweepy.TweepyException as e:
        error_str = str(e)
        if "403" in error_str or "Forbidden" in error_str:
            print(f"[Community Notes] Access denied - account may not have Community Notes API access enabled: {e}")
        elif "404" in error_str:
            print(f"[Community Notes] Endpoint not found - Community Notes API may not be available: {e}")
        else:
            print(f"[Community Notes] API error: {e}")
            backoff_multiplier += 1
        return 0
    except Exception as e:
        print(f"[Community Notes] Unexpected error: {e}")
        return 0
    
    # Load previously written notes to avoid duplicates
    written_notes = {}
    if os.path.exists(COMMUNITY_NOTES_WRITTEN_FILE):
        try:
            with open(COMMUNITY_NOTES_WRITTEN_FILE, 'r') as f:
                written_notes = json.load(f)
        except Exception as e:
            print(f"[Community Notes] Error loading written notes file: {e}")
    
    # Refresh ratings from Twitter at START of run (before limit calculations)
    # This ensures hit rate calculations use current data instead of stale data from previous run
    production_notes_count = sum(1 for note_data in written_notes.values() 
                                  if isinstance(note_data, dict) and note_data.get('note') 
                                  and not note_data.get('test_mode', False) 
                                  and not note_data.get('not_needed', False))
    
    if production_notes_count > 0:
        try:
            log_to_file("\n" + "=" * 80)
            log_to_file("START-OF-RUN RATINGS REFRESH")
            log_to_file("=" * 80)
            print(f"[Community Notes] Refreshing ratings for {production_notes_count} production notes...")
        
            # Re-establish OAuth session for ratings refresh
            cn_api_key = keys.get('CN_XAPI_key') or keys.get('XAPI_key')
            cn_api_secret = keys.get('CN_XAPI_secret') or keys.get('XAPI_secret')
            cn_access_token = keys.get('CN_access_token') or keys.get('access_token')
            cn_access_secret = keys.get('CN_access_token_secret') or keys.get('access_token_secret')
            
            oauth_refresh = OAuth1Session(
                client_key=cn_api_key,
                client_secret=cn_api_secret,
                resource_owner_key=cn_access_token,
                resource_owner_secret=cn_access_secret
            )
            
            refresh_response = oauth_refresh.get(
                "https://api.x.com/2/notes/search/notes_written",
                params={
                    "test_mode": "false",  # Always fetch production notes
                    "max_results": 100,  # Fetch up to 100 production notes for accurate metrics
                    "note.fields": "id,info,status,test_result"
                }
            )
            
            if refresh_response.status_code == 200:
                refresh_data = refresh_response.json()
                
                if 'data' in refresh_data:
                    # Update local cn_written file with current Twitter ratings
                    updated_count = 0
                    for note in refresh_data['data']:
                        note_info = note.get('info', {})
                        post_id = note_info.get('post_id', 'unknown')
                        status = note.get('status', 'N/A')
                        
                        if post_id in written_notes:
                            # Update rating status
                            written_notes[post_id]['twitter_rating_status'] = status
                            
                            # Also save test_result buckets if available
                            if 'test_result' in note and 'evaluation_outcome' in note['test_result']:
                                scores = {}
                                for outcome in note['test_result']['evaluation_outcome']:
                                    evaluator_type = outcome.get('evaluator_type', '')
                                    score_bucket = outcome.get('evaluator_score_bucket', '')
                                    scores[evaluator_type] = score_bucket
                                written_notes[post_id]['twitter_test_result_buckets'] = scores
                            
                            updated_count += 1
                    
                    if updated_count > 0:
                        with _atomic_open(COMMUNITY_NOTES_WRITTEN_FILE) as f:
                            json.dump(written_notes, f, indent=2)
                        log_to_file(f"REFRESHED: Updated ratings for {updated_count} notes")
                        print(f"[Community Notes] Refreshed ratings for {updated_count} notes")
                else:
                    log_to_file("REFRESH WARNING: No notes data in response")
            else:
                log_to_file(f"REFRESH FAILED: HTTP {refresh_response.status_code} - {refresh_response.text}")
            
            log_to_file("=" * 80 + "\n")
        except Exception as refresh_error:
            log_to_file(f"REFRESH ERROR: {refresh_error}")
            import traceback
            log_to_file(traceback.format_exc())
            print(f"[Community Notes] Warning: Could not refresh ratings: {refresh_error}")
    
    notes_written = 0
    posts_skipped_already_written = 0
    posts_ai_note_limit = 0  # posts X refused because they already have the maximum number of AI notes
    posts_not_needing_notes = 0
    posts_failed_generation = 0
    stopped_at_limit = False  # True when the run stopped because the daily writing limit was reached (not a failure)
    posts = resp.get('data', [])
    includes = resp.get('includes', {})
    for tweet in list(posts) + list(includes.get('tweets', []) or []):
        use_note_tweet_text(tweet)  # long posts: the full text instead of the first 280 characters
    
    # Define writing limit calculation function (needed for early limit check in loop)
    def calculate_writing_limit(written_notes, username):
        """
        Calculate Twitter's writing limit based on note performance.
        
        Returns dict with:
            WL: Daily writing limit
            WL_L: Internal writing limit (before DN_30 adjustment)
            NH_5: Number of CRNH in last 5 non-NMR notes
            NH_10: Number of CRNH in last 10 non-NMR notes
            HR_R: Recent hit rate (last 20 notes)
            HR_L: Longer-term hit rate (last 100 notes)
            DN_30: Average daily notes in last 30 days
            T: Total notes written
        """
        import math
        from datetime import datetime, timedelta
        
        # Get all notes with status (excluding not_needed, None notes, test mode)
        all_notes = []
        for post_id, data in written_notes.items():
            if isinstance(data, dict) and data.get('note') is not None and not data.get('test_mode', False) and not data.get('not_needed', False):
                status = data.get('twitter_rating_status', 'needs_more_ratings')
                timestamp = data.get('timestamp', '')
                all_notes.append({
                    'post_id': post_id,
                    'status': status,
                    'timestamp': timestamp
                })
        
        # Sort by timestamp (most recent first)
        all_notes.sort(key=lambda x: x['timestamp'], reverse=True)
        
        T = len(all_notes)  # Total notes written
        
        # Get non-NMR notes (for NH calculations)
        non_nmr_notes = [n for n in all_notes if n['status'] != 'needs_more_ratings']
        
        # NH_5: Number of CRNH in last 5 non-NMR notes
        NH_5 = sum(1 for n in non_nmr_notes[:5] if n['status'] == 'currently_rated_not_helpful')
        
        # NH_10: Number of CRNH in last 10 non-NMR notes
        NH_10 = sum(1 for n in non_nmr_notes[:10] if n['status'] == 'currently_rated_not_helpful')
        
        # Calculate hit rates
        def calc_hit_rate(notes):
            if not notes:
                return 0.0
            crh = sum(1 for n in notes if n['status'] == 'currently_rated_helpful')
            crnh = sum(1 for n in notes if n['status'] == 'currently_rated_not_helpful')
            return (crh - crnh) / len(notes) if len(notes) > 0 else 0.0
        
        HR_R = calc_hit_rate(all_notes[:20])  # Recent hit rate (last 20)
        HR_L = calc_hit_rate(all_notes[:100])  # Long-term hit rate (last 100)
        
        # DN_30: Average daily notes in last 30 days
        now = datetime.now()
        thirty_days_ago = now - timedelta(days=30)
        recent_notes = []
        for note in all_notes:
            try:
                note_time = datetime.fromisoformat(note['timestamp'])
                if note_time >= thirty_days_ago:
                    recent_notes.append(note)
            except:
                pass
        DN_30 = len(recent_notes) / 30.0 if recent_notes else 0.0
        
        # Calculate writing limit
        if NH_10 >= 8:
            WL = 2
            WL_L = None
        elif NH_5 >= 3:
            WL = 5
            WL_L = None
        else:
            if T < 20:  # New writer
                WL = 10
                WL_L = None
            else:
                # Calculate WL_L based on hit rates
                if HR_L < 0.1:
                    WL_L = 200 * max(HR_R, HR_L)
                elif HR_L < 0.15:
                    WL_L = 20 + 1600 * (HR_L - 0.1)
                elif HR_L < 0.2:
                    WL_L = 100 + 8000 * (HR_L - 0.15)
                else:
                    WL_L = 500
                
                # WL = max(5, floor(min(DN_30 * 5, WL_L)))
                WL = max(5, math.floor(min(DN_30 * 5, WL_L)))
        
        return {
            'WL': WL,
            'WL_L': WL_L,
            'NH_5': NH_5,
            'NH_10': NH_10,
            'HR_R': HR_R,
            'HR_L': HR_L,
            'DN_30': DN_30,
            'T': T
        }
    
    print(f"[Community Notes] Found {len(posts)} eligible posts")
    log_to_file(f"Found {len(posts)} eligible posts to process")
    
    for post_data in posts:
        post_id = str(post_data.get('id'))
        
        
        log_to_file("\n" + "-" * 80)
        log_to_file(f"POST ID: {post_id}")
        # Skip if we've already written a note for this post
        if post_id in written_notes:
            if written_notes[post_id].get('ai_note_limit_reached'):
                log_to_file("STATUS: SKIPPED (post already has the maximum number of AI notes)")
                posts_skipped_already_written += 1
                continue
            # Check if it's marked as not_needed
            if written_notes[post_id].get('not_needed'):
                print(f"[Community Notes] Post {post_id} previously flagged as not needing a note, skipping")
                log_to_file(f"STATUS: SKIPPED (not_needed) - {written_notes[post_id].get('not_needed_reason', 'no reason given')[:100]}")
                posts_skipped_already_written += 1
                continue
            else:
                print(f"[Community Notes] Skipping {post_id} - already written note")
                log_to_file("STATUS: SKIPPED (already wrote note)")
                posts_skipped_already_written += 1
                continue

        log_to_file(f"POST TEXT: {post_data.get('text', '')}")
        log_to_file(f"AUTHOR ID: {post_data.get('author_id')}")
        log_to_file(f"CREATED AT: {post_data.get('created_at')}")
        
        # Check writing limit BEFORE processing to avoid wasting API calls
        if not args.dryrun and not test_mode:
            # Calculate current writing limit based on performance
            wl_metrics = calculate_writing_limit(written_notes, username)
            current_limit = wl_metrics['WL']
            
            # Count notes written in last 24 hours (production notes only)
            now = datetime.datetime.now()
            twenty_four_hours_ago = now - datetime.timedelta(hours=24)
            notes_last_24h = 0
            for pid, note_data in written_notes.items():
                if isinstance(note_data, dict) and note_data.get('note') and not note_data.get('test_mode', False) and not note_data.get('not_needed', False):
                    try:
                        note_time = datetime.datetime.fromisoformat(note_data['timestamp'])
                        if note_time >= twenty_four_hours_ago:
                            notes_last_24h += 1
                    except:
                        pass
            
            log_to_file(f"EARLY LIMIT CHECK: {notes_last_24h}/{current_limit} notes written in last 24 hours")
            print(f"[Community Notes] Early limit check: {notes_last_24h}/{current_limit} notes in last 24h")
            
            if notes_last_24h >= current_limit:
                log_to_file(f"WRITING LIMIT REACHED: Stopping CN processing before expensive analysis (limit applies to 24-hour rolling window)")
                print(f"[Community Notes] Daily writing limit reached ({current_limit}). Stopping processing.")
                stopped_at_limit = True
                break  # Exit the main processing loop immediately
        
        # Extract suggested source links from post data (provided by Twitter Community Notes)
        suggested_urls = []
        suggested_urls_with_counts = []  # Store URLs with their counts for the prompt
        
        # Try the _with_counts version first (has count data)
        suggested_links_data = post_data.get('suggested_source_links_with_counts')
        
        if suggested_links_data:
            # Extract URLs and counts
            for link_data in suggested_links_data:
                if isinstance(link_data, dict):
                    url = link_data.get('url')
                    count = link_data.get('count', '1')
                    if url:
                        suggested_urls.append(url)
                        suggested_urls_with_counts.append({"url": url, "count": count})
                        log_to_file(f"  Suggested URL: {url} (count: {count})")
            
            if suggested_urls:
                log_to_file(f"SUGGESTED URLs: {len(suggested_urls)} found - {', '.join(suggested_urls)}")
        else:
            # Fallback to plain suggested_source_links (no count data)
            suggested_links_data = post_data.get('suggested_source_links')
            if suggested_links_data:
                suggested_urls = [url for url in suggested_links_data if isinstance(url, str)]
                suggested_urls_with_counts = [{"url": url, "count": "1"} for url in suggested_urls]
                if suggested_urls:
                    log_to_file(f"SUGGESTED URLs: {len(suggested_urls)} found - {', '.join(suggested_urls)}")
            else:
                log_to_file("SUGGESTED URLs: None provided")
                
        # Convert post dict to Tweepy-like object for compatibility with existing functions
        # Create a mock tweet object
        class MockTweet:
            def __init__(self, data):
                self.id = data.get('id')
                self.text = data.get('text', '')
                self.author_id = data.get('author_id')
                self.created_at = data.get('created_at')
                self.conversation_id = data.get('conversation_id')
                self.referenced_tweets = data.get('referenced_tweets', [])
                self.attachments = data.get('attachments', {})
                self.entities = data.get('entities', {})
        
        post = MockTweet(post_data)
        
        # Get full context for the post
        try:
            log_to_file("STATUS: Processing")
            
            # Retry logic for get_tweet_context (handles network errors)
            max_context_retries = 3
            context = None
            for attempt in range(max_context_retries):
                try:
                    context = get_tweet_context(post, includes, bot_username=username)
                    break  # Success - exit retry loop
                except (requests.exceptions.ConnectionError, 
                        http.client.RemoteDisconnected,
                        urllib3.exceptions.ProtocolError) as net_err:
                    if attempt < max_context_retries - 1:
                        retry_delay = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                        print(f"[Community Notes] Network error fetching context for {post_id}, retrying in {retry_delay}s (attempt {attempt + 1}/{max_context_retries})")
                        log_to_file(f"NETWORK ERROR: {net_err}, retrying in {retry_delay}s")
                        import time
                        time.sleep(retry_delay)
                    else:
                        print(f"[Community Notes] Failed to fetch context after {max_context_retries} attempts: {net_err}")
                        log_to_file(f"CONTEXT FETCH FAILED: {net_err}")
                        raise  # Re-raise to trigger outer exception handler
            
            if context is None:
                raise Exception("Failed to get context after retries")
                
            log_to_file(f"CONTEXT: Gathered {len(context.get('ancestor_chain', []))} ancestor tweets, {len(context.get('media', []))} media items")
            
            # Save the conversation context to ancestor_chains for reflection building
            # This allows reflections to include Community Notes threads
            conv_id = str(post.conversation_id) if hasattr(post, 'conversation_id') else str(post_id)
            if context.get('ancestor_chain'):
                additional_context = {
                    'thread_tweets': context.get('thread_tweets', []),
                    'bot_replies': context.get('bot_replies_in_thread', []),
                    'media': context.get('media', [])
                }
                save_ancestor_chain(conv_id, context['ancestor_chain'], additional_context)
                log_to_file(f"SAVED CONTEXT: Conversation {conv_id} saved to ancestor_chains.json")
            
            context['mention'] = post
            context['community_note'] = True  # fact_check adds note-style satire-account guidance
            if satire_handle(post.author_id):
                log_to_file(f"SATIRE ACCOUNT: @{satire_handle(post.author_id)} - asking for a note in kind")

            # Build context instructions with suggested URLs if available
            suggested_urls_text = ""
            if suggested_urls:
                # Format URLs with their suggestion counts
                urls_formatted = []
                for item in suggested_urls_with_counts:
                    url = item['url']
                    count = item['count']
                    urls_formatted.append(f"{url} (suggested {count} times)")
                
                suggested_urls_text = f"\n- SUGGESTED SOURCE URLs (provided by Twitter Community Notes):\n  {chr(10).join(['  • ' + u for u in urls_formatted])}\n  These URLs were suggested by Community Notes contributors. Consider using them if they're relevant and reliable, but verify them first. If they link to only posts on x.com, attempt to find additional sources." 
                log_to_file(f"Added {len(suggested_urls)} suggested URLs with counts to prompt")
            
            # Get current ClaimOpinion score distribution
            score_dist = get_score_distribution(username)
            score_guidance = ""
            examples_text = ""
            
            # Always add rating examples if available
            examples = get_score_examples(username, num_high=3, num_low=2)
            if examples['helpful_examples'] or examples['not_helpful_examples']:
                examples_text = "\n\n- RATING EXAMPLES (learn from actual user feedback):"
                
                if examples['helpful_examples']:
                    examples_text += "\n  HELPFUL NOTES (rated helpful by Twitter users - emulate this style):"
                    for i, ex in enumerate(examples['helpful_examples'], 1):
                        # Include post text if available (fail gracefully if missing)
                        post_text_snippet = ""
                        if ex.get('post_text'):
                            # Truncate long posts to 280 chars for readability
                            truncated_post = ex['post_text'][:280] + "..." if len(ex['post_text']) > 280 else ex['post_text']
                            post_text_snippet = f"\n       Original post: \"{truncated_post}\""
                        examples_text += f"\n    {i}. Note: \"{ex['note']}\"{post_text_snippet}"
                
                if examples['not_helpful_examples']:
                    examples_text += "\n  NOT HELPFUL NOTES (rated not helpful by Twitter users - avoid this style):"
                    for i, ex in enumerate(examples['not_helpful_examples'], 1):
                        # Include post text if available (fail gracefully if missing)
                        post_text_snippet = ""
                        if ex.get('post_text'):
                            # Truncate long posts to 100 chars for readability
                            truncated_post = ex['post_text'][:280] + "..." if len(ex['post_text']) > 100 else ex['post_text']
                            post_text_snippet = f"\n       Original post: \"{truncated_post}\""
                        examples_text += f"\n    {i}. Note: \"{ex['note']}\"{post_text_snippet}"
            
            if score_dist['count'] > 0 and not satire_handle(post.author_id):  # satire notes skip the neutrality push
                score_guidance =f"\n- CRITICAL NEUTRALITY REQUIREMENT: Your recent notes scored {score_dist['high_pct']:.1f}% High, {score_dist['medium_pct']:.1f}% Medium, {score_dist['low_pct']:.1f}% Low on Twitter's ClaimOpinion scale (higher scores = more neutral/fact-based). Twitter REQUIRES at least 30% High scores and no more than 30% Low scores. "
                if score_dist['high_pct'] < 32:
                    score_guidance += f"You are currently BELOW the 30% High threshold. You MUST write extremely neutrally"
                elif score_dist['low_pct'] >= 25:
                    score_guidance += f"You are approaching the 30% Low limit. Write more neutrally - stick to facts and avoid subjective language."
                else:
                    score_guidance += f"You are within acceptable ranges. Continue writing neutral, fact-based notes."
            
            # Add post timestamp for temporal awareness
            post_created_at = post_data.get('created_at', 'unknown')
            timestamp_context = f"\n- IMPORTANT TEMPORAL CONTEXT: The post you are fact-checking was posted on {post_created_at}. When evaluating time-sensitive claims (like 'yesterday', 'today', 'recently', etc.), interpret them relative to this post date, NOT the current date. Example: If the post says 'yesterday' and was posted on Jan 8, 2026, it refers to Jan 7, 2026."
            
            cn_blocked_hint = blocked_domains_hint()
            context['context_instructions'] = f"\nPrompt: This post has been flagged as potentially needing a Community Note. Analyze it for misleading claims and create a draft community note{timestamp_context}{suggested_urls_text}{score_guidance}{examples_text}\n\
                - CRITICAL URL REQUIREMENTS: Provide ONLY direct, specific source URLs (e.g., https://news-site.com/2025/12/specific-article-title, NOT generic pages like https://news-site.com/search). URLs must link directly to the exact article, study, or data that supports your fact-check. Do NOT use search pages, photo galleries, media indexes, or landing pages. Each URL must be a complete, working link to a source that ***supports the content of your note***.\n\
                - CRITICAL: Only cite pages that can be read without a login, paywall, or bot check. These sites block automated readers, so cite other sources for the same facts: {cn_blocked_hint}\n\
                - CRITICAL: Double check time sensitve information with a web search (current status of public figures, laws etc.)\n\
                - CRITICAL: Remain anonymous: Do not say who you are. Do not mention the models. Do not talk about consensus of the models \n\
                - Search for information on drafting successful community notes if needed.\n\
                - Only provide a note for the tweet in question. Do not fact check the thread.\n\
                - Do not assume a current events with similar details are the same event. When correcting details about an event ensure you are discussing the same event\n\
\n\
                MANDATORY OUTPUT FORMAT:\n\
\n\
                REASONING:\n\
                [Your analysis of the post and why it needs or doesn't need a note. Think through the claim, verify facts, and explain your conclusion.]\n\
\n\
                NOTE:\n\
                [The actual community note text - MUST be under 280 characters minus one character per source URL. Be extremely concise. If the post doesn't need a note, write 'NO NOTE NEEDED']\n\
\n\
                CLASSIFICATION:\n\
                [Either 'not_misleading' or 'misinformed_or_potentially_misleading']\n\
\n\
                CRITICAL RULES:\n\
                - NOTE section: Maximum 280 characters minus 1 per URL (e.g., with 2 URLs: 278 chars max)\n\
                - If post doesn't need a note: Write 'NO NOTE NEEDED' in NOTE section\n\
                - For misleading posts: Explain what's wrong and include source URLs in NOTE section\n\
                - For posts that are NOT misleading, state why and and cite authoritative sources\n\
                - Every NOTE (except NO NOTE NEEDED) MUST include at least one URL\n\
                - CLASSIFICATION: Use 'not_misleading' ONLY if the original post is demonstrably accurate/correct to announce this to other note writers\n\
                - CLASSIFICATION: Use 'misinformed_or_potentially_misleading' if NOTE corrects or questions the post\n\
                - The final pass should browse URLs to verify they support your note\n\
                - You MUST use this exact format with REASONING, NOTE, and CLASSIFICATION sections"
            
            post_text = post.text
            
            print(f"[Community Notes] Analyzing post {post_id}: {post_text[:100]}...")
            log_to_file("GENERATING NOTE: Using ConSenseAI fact-checking pipeline")
            
            # Use fact_check in generate_only mode to get the note text (disable extended thinking to save tokens)
            note_text = fact_check(post_text, post_id, context=context, generate_only=True, enable_extended_thinking=False)
            
            if not isinstance(note_text, str) or not note_text:
                print(f"[Community Notes] No note generated for {post_id}")
                log_to_file("NOTE GENERATION: Failed (empty response)")
                posts_failed_generation += 1
                continue
            
            log_to_file(f"NOTE GENERATED ({len(note_text)} chars):")
            log_to_file(note_text)
            
            # Check if model determined no note is needed
            if "no note needed" in note_text.lower():
                log_to_file("NO NOTE NEEDED")
                log_to_file(f"SKIPPING: Model determined post doesn't require a note")
                posts_not_needing_notes += 1
                continue
            
            # Parse mandatory format sections: REASONING, NOTE, CLASSIFICATION
            # Store original note with attribution for retry context
            original_note_with_attribution = note_text
            combining_model_name = None
            
            # First remove model attribution lines
            lines = note_text.split('\n')
            filtered_lines = []
            for line in lines:
                # Skip lines that contain model attribution but extract combining model
                if line.strip().startswith('Combined by:'):
                    parts = line.strip().split('Combined by:')
                    if len(parts) > 1:
                        combining_model_name = parts[1].strip().split()[0]
                    continue
                if line.strip().startswith('Generated by:'):
                    continue
                filtered_lines.append(line)
            no_attribution_text = '\n'.join(filtered_lines).strip()
            
            # Parse sections from the mandatory format
            reasoning_section = ""
            note_section = ""
            classification_section = ""
            
            current_section = None
            section_lines = {'reasoning': [], 'note': [], 'classification': []}
            
            for line in filtered_lines:
                line_stripped = line.strip()
                if line_stripped.upper().startswith('REASONING:'):
                    current_section = 'reasoning'
                    # Capture content on same line after "REASONING:"
                    remainder = line_stripped[10:].strip()
                    if remainder:
                        section_lines['reasoning'].append(remainder)
                elif line_stripped.upper().startswith('NOTE:'):
                    current_section = 'note'
                    remainder = line_stripped[5:].strip()
                    if remainder:
                        section_lines['note'].append(remainder)
                elif line_stripped.upper().startswith('CLASSIFICATION:'):
                    current_section = 'classification'
                    remainder = line_stripped[15:].strip()
                    if remainder:
                        section_lines['classification'].append(remainder)
                elif current_section and line_stripped:
                    section_lines[current_section].append(line_stripped)
            
            reasoning_section = ' '.join(section_lines['reasoning']).strip()
            note_section = ' '.join(section_lines['note']).strip()
            classification_section = section_lines['classification'][0].strip() if section_lines['classification'] else ""
            
            # Use note_section as the clean_note_text
            clean_note_text = note_section
            
            # Log parsed sections
            log_to_file(f"PARSED REASONING ({len(reasoning_section)} chars): {reasoning_section[:200]}..." if len(reasoning_section) > 200 else f"PARSED REASONING: {reasoning_section}")
            log_to_file(f"PARSED NOTE ({len(note_section)} chars): {note_section}")
            log_to_file(f"PARSED CLASSIFICATION: {classification_section}")
            if combining_model_name:
                log_to_file(f"COMBINING MODEL: {combining_model_name}")
            
            # Determine classification from parsed CLASSIFICATION section
            # Fall back to content-based detection if section is missing/invalid
            if classification_section.lower() in ['not_misleading', 'not misleading']:
                classification = "not_misleading"
                log_to_file(f"CLASSIFICATION: {classification} (from CLASSIFICATION section)")
            elif classification_section.lower() in ['misinformed_or_potentially_misleading', 'misinformed', 'misleading']:
                classification = "misinformed_or_potentially_misleading"
                log_to_file(f"CLASSIFICATION: {classification} (from CLASSIFICATION section)")
            else:
                # Fallback to content-based detection
                log_to_file(f"WARNING: Invalid or missing CLASSIFICATION section, using content-based detection")
                note_lower = clean_note_text.lower()
                not_misleading_phrases = [
                    'this post is not misleading',
                    'this information is not misleading',
                    'this is not misleading',
                    'the post is not misleading',
                    'the information is not misleading',
                    'this claim is not misleading',
                    'this statement is not misleading'
                ]
                is_not_misleading = any(note_lower.startswith(phrase) for phrase in not_misleading_phrases)
                if is_not_misleading:
                    classification = "not_misleading"
                    log_to_file(f"CLASSIFICATION: {classification} (fallback: note states post is not misleading)")
                else:
                    classification = "misinformed_or_potentially_misleading"
                    log_to_file(f"CLASSIFICATION: {classification} (fallback: note appears to correct misinformation)")
            
            # Verify note contains at least one URL (required by API)
            import re
            url_pattern = re.compile(r'https?://\S+')
            if not url_pattern.search(note_text):
                log_to_file("ERROR: Note missing required URL - skipping submission")
                log_to_file(f"Note without URL: {note_text}")
                posts_failed_generation += 1
                continue
            
            # Validate note meets Community Notes requirements
            # Requirements: 1-280 chars effective length, valid URLs, appropriate tone, addresses claims
            import re
            import requests
            import html
            
            # Use Twitter's URL extraction pattern for accurate effective length calculation
            url_pattern = re.compile(
                r"""
                (?:
                    https?://               # optional scheme
                )?
                (?:www\.)?                  # optional www
                [\w\-._~%]+                 # subdomain or domain name chars
                \.[a-zA-Z]{2,}              # dot + top level domain (≥2 letters)
                (?:/[^\s]*)?                # optional query/fragment
                """,
                re.VERBOSE,
            )
            # Replace or drop cited pages the bot can't read (see repair_note_links)
            clean_note_text, link_repair_summary, unreadable_links = repair_note_links(clean_note_text, log_to_file)
            urls_in_note = url_pattern.findall(clean_note_text)
            
            # Calculate effective length (URLs count as 1 char each for Community Notes)
            text_without_urls = url_pattern.sub('', clean_note_text)
            effective_length = len(text_without_urls) + len(urls_in_note)
            
            # Validation functions
            def validate_url_validity(note_text):
                """Check if all URLs return HTTP 200 using Twitter's official logic. Returns (passed, details)."""
                import html
                
                # Unescape HTML entities (Twitter's unescape function)
                def unescape(text):
                    return html.unescape(html.unescape(text)) if isinstance(text, str) else text
                
                # Extract URLs using Twitter's regex pattern
                def extract_urls(text):
                    """Return list of URL variants for each URL found."""
                    pattern = re.compile(
                        r"""
                        (?:
                            https?://               # optional scheme
                        )?
                        (?:www\.)?                  # optional www
                        [\w\-._~%]+                 # subdomain or domain name chars
                        \.[a-zA-Z]{2,}              # dot + top level domain (≥2 letters)
                        (?:/[^\s]*)?                # optional query/fragment
                        """,
                        re.VERBOSE,
                    )
                    raw_matches = pattern.findall(text)
                    
                    # Strip common trailing punctuation and create variants
                    strip_trailing = ".,;:!?)]}\"'"
                    results = []
                    for match in raw_matches:
                        variants = [match]
                        stripped_variant = match.rstrip(strip_trailing)
                        if stripped_variant != match:
                            variants.append(stripped_variant)
                        results.append(variants)
                    return results
                
                # Check single URL
                def check_url(url):
                    """Check if URL returns HTTP 200. Retries with browser headers and scheme handling."""
                    # Auto-add HTTPS scheme if missing (AI models sometimes omit it)
                    if not url.startswith(('http://', 'https://')):
                        url = 'https://' + url
                    
                    # Same honest link-checker headers as repair_note_links, so a page that
                    # passed link repair also passes this check (a fake Chrome user agent
                    # is blocked by bot protection on many sites).
                    headers = _CN_BROWSER_HEADERS
                    
                    # Retry logic: Twitter docs say "retries for a short time"
                    for attempt in range(2):
                        try:
                            # Try HEAD first (faster)
                            response = requests.head(url, timeout=10, allow_redirects=True, headers=headers)
                            if response.status_code == 200:
                                return True
                            # Try GET if HEAD doesn't return 200
                            response = requests.get(url, timeout=10, allow_redirects=True, headers=headers, stream=True)
                            return response.status_code == 200
                        except requests.RequestException:
                            if attempt == 0:
                                # Retry once on failure
                                continue
                            return False
                    return False
                
                # Main validation logic (matches Twitter's check_all_urls_for_note)
                note_text_unescaped = unescape(note_text)
                url_variant_lists = extract_urls(note_text_unescaped)
                
                if len(url_variant_lists) == 0:
                    return False, "No URLs found in note text"
                
                for url_variant_list in url_variant_lists:
                    at_least_one_good_url_variant = False
                    for url_variant in url_variant_list:
                        if check_url(url_variant):
                            at_least_one_good_url_variant = True
                            break
                    if not at_least_one_good_url_variant:
                        return False, f"No valid URL variant found for {url_variant_list[0]}"
                
                return True, f"All {len(url_variant_lists)} URLs validated (HTTP 200)"
            
            def validate_harassment_abuse(text):
                """Check for inflammatory language. Returns (passed, details)."""
                # Words that suggest harassment, sarcasm, or mockery
                inflammatory = ['stupid', 'idiot', 'moron', 'dumb', 'ridiculous', 'absurd', 'pathetic', 
                               'laughable', 'joke', 'clown', 'loser', 'fool', 'insane', 'crazy']
                
                text_lower = text.lower()
                found = [word for word in inflammatory if word in text_lower]
                
                if found:
                    return False, f"Contains inflammatory language: {', '.join(found)}"
                
                # Check for excessive punctuation (!!!!, ????)
                if '!!!' in text or '???' in text:
                    return False, "Excessive punctuation suggests emotional tone"
                
                # Check for all caps words (excluding acronyms like USA, FBI)
                words = text.split()
                caps_words = [w for w in words if w.isupper() and len(w) > 3]
                if len(caps_words) > 1:
                    return False, f"Multiple all-caps words suggest shouting: {', '.join(caps_words[:3])}"
                
                return True, "Tone is neutral and professional"
            
            def validate_claim_opinion(text):
                """Check if note addresses claims without opinion/speculation. Returns (passed, details)."""
                # Opinion/speculation words that should be avoided
                speculation_words = ['may', 'might', 'could', 'possibly', 'likely', 'unlikely', 
                                    'appears', 'seems', 'suggests', 'indicates', 'implies', 
                                    'probably', 'perhaps', 'maybe', 'allegedly']
                
                text_lower = text.lower()
                found_speculation = [word for word in speculation_words if f' {word} ' in f' {text_lower} ']
                
                if found_speculation:
                    return False, f"Contains speculative language: {', '.join(found_speculation[:3])}"
                
                # Check for subjective judgments
                subjective = ['misleading', 'false', 'wrong', 'incorrect', 'inaccurate', 'untrue']
                found_subjective = [word for word in subjective if word in text_lower]
                
                if found_subjective:
                    return False, f"Contains subjective judgments - state facts instead: {', '.join(found_subjective[:2])}"
                
                # Good: should contain factual indicators
                factual_indicators = ['according to', 'data shows', 'records show', 'reported', 
                                     'confirmed', 'verified', 'documented', 'published']
                has_factual = any(indicator in text_lower for indicator in factual_indicators)
                
                if not has_factual and len(text) > 100:
                    return False, "Note should cite sources with phrases like 'according to', 'data shows', etc."
                
                return True, "Addresses claims with facts, not opinion"
            
            # Run validations
            validation_results = []
            
            # 1. Length validation (existing)
            length_valid = effective_length <= 280
            validation_results.append(("Length", length_valid, f"{effective_length}/280 chars" if length_valid else f"{effective_length}/280 chars - TOO LONG"))
            
            # 2. URL Validity (95%+ must pass) - Uses Twitter's official validator logic
            url_valid, url_details = validate_url_validity(clean_note_text)
            if not url_valid and unreadable_links:
                url_details += (" | Unreadable links - replace each with a different, readable page that supports the same claim"
                                " (and update any outlet named in the text): "
                                + "; ".join(f"{u} ({why})" for u, why in unreadable_links.items()))
            validation_results.append(("UrlValidity", url_valid, url_details))
            
            # 3. Twitter's Evaluate Note API - Always evaluate on initial attempt
            twitter_eval_valid = False  # Default to False - must get valid score to pass
            twitter_eval_details = "Not evaluated"
            twitter_claim_score = None
            
            # Check if score validation is disabled via command line flag
            skip_score_check = getattr(args, 'cn_skip_score_check', False)
            
            # Retry API call up to 3 times on connection errors
            if True:  # Always call API for logging
                import time  # Need explicit import for time.sleep in retry logic
                max_api_retries = 3
                for api_attempt in range(max_api_retries):
                    try:
                        # Call Twitter's evaluate_note API for official scoring
                        eval_payload = {
                            "note_text": clean_note_text,
                            "post_id": post_id
                        }
                        
                        eval_response = oauth.post(
                            "https://api.x.com/2/evaluate_note",
                            json=eval_payload
                        )
                        
                        if eval_response.status_code == 200:
                            eval_data = eval_response.json()
                            
                            if 'data' in eval_data and 'claim_opinion_score' in eval_data['data']:
                                twitter_claim_score = eval_data['data']['claim_opinion_score']
                                
                                # Use dynamic threshold based on rolling score distribution
                                # Rules: At least 30% must be High, no more than 30% can be Low
                                should_reject, rejection_reason = should_reject_score(username, twitter_claim_score)
                                
                                if skip_score_check and twitter_claim_score < CN_LOW_SCORE_THRESHOLD:
                                    # Low-scored notes are rated helpful far less often, and each one uses a daily
                                    # writing slot, so they are rejected even when the score check is skipped.
                                    twitter_eval_valid = False
                                    twitter_eval_details = f"Score: {twitter_claim_score:.3f} → Low (REJECTED: Low-scored notes are not submitted)"
                                elif skip_score_check:
                                    # Auto-pass Medium/High scores but log the score prediction
                                    twitter_eval_valid = True
                                    twitter_eval_details = f"{rejection_reason} (auto-passed via --cn_skip_score_check)"
                                elif should_reject:
                                    twitter_eval_valid = False
                                    twitter_eval_details = rejection_reason
                                else:
                                    twitter_eval_valid = True
                                    twitter_eval_details = rejection_reason
                                break  # Success - exit retry loop
                            else:
                                # API returned no score - this is a real failure, not a connection issue
                                twitter_eval_valid = False
                                twitter_eval_details = "API returned no score - note may not be scoreable"
                                log_to_file(f"TWITTER EVALUATE API: No claim_opinion_score in response")
                                break  # Don't retry - this is a real response
                        else:
                            # API error - could be temporary, retry
                            if api_attempt < max_api_retries - 1:
                                log_to_file(f"TWITTER EVALUATE API ERROR: HTTP {eval_response.status_code} - retrying API call ({api_attempt + 1}/{max_api_retries})")
                                time.sleep(2)  # Brief delay before retry
                                continue
                            else:
                                twitter_eval_valid = False
                                twitter_eval_details = f"API error: HTTP {eval_response.status_code} after {max_api_retries} attempts"
                                log_to_file(f"TWITTER EVALUATE API ERROR: HTTP {eval_response.status_code} - {eval_response.text} - all retries exhausted")
                    except Exception as eval_error:
                        # Connection error - retry if we have attempts left
                        if api_attempt < max_api_retries - 1:
                            log_to_file(f"TWITTER EVALUATE API EXCEPTION: {eval_error} - retrying API call ({api_attempt + 1}/{max_api_retries})")
                            time.sleep(2)  # Brief delay before retry
                            continue
                        else:
                            # All retries exhausted
                            twitter_eval_valid = False
                            twitter_eval_details = f"API connection failed after {max_api_retries} attempts: {str(eval_error)}"
                            log_to_file(f"TWITTER EVALUATE API EXCEPTION: {eval_error} - all retries exhausted")
            
            if satire_handle(post.author_id):
                # In-character notes on satire accounts score low on neutrality by design: never reject them for it.
                twitter_eval_valid = True
                twitter_eval_details = f"{twitter_eval_details} (score check skipped: satire account @{satire_handle(post.author_id)})"
            validation_results.append(("TwitterEvaluate", twitter_eval_valid, twitter_eval_details))
            
            # 4. Harassment/Abuse (98%+ must pass) - COMMENTED OUT (TOO TWITCHY)
            # harassment_valid, harassment_details = validate_harassment_abuse(clean_note_text)
            # validation_results.append(("HarassmentAbuse", harassment_valid, harassment_details))
            
            # 5. Claim/Opinion (30%+ must pass) - COMMENTED OUT (replaced by Twitter API)
            # claim_valid, claim_details = validate_claim_opinion(clean_note_text)
            # validation_results.append(("ClaimOpinion", claim_valid, claim_details))
            
            # Log validation results so far
            log_to_file("INITIAL VALIDATION RESULTS:")
            for name, passed, details in validation_results:
                status = "✓ PASS" if passed else "✗ FAIL"
                log_to_file(f"  {name}: {status} - {details}")
            
            # Run helpfulness verification BEFORE retry loop (for initial note)
            # Only run if basic validations (length, URLs) passed to avoid wasting API calls
            basic_validations_passed = length_valid and url_valid
            
            # Initialize helpfulness verification variables (may be overwritten if verification runs)
            helpfulness_valid = True
            improvement_suggestions = ''
            improved_note = ''
            post_not_needed = False  # set when the verifier decides no note is needed
            last_retry_no_note = False  # True when the most recent retry model said no note is needed
            
            if getattr(args, 'cn_verify_helpfulness', False) and basic_validations_passed:
                print(f"[Community Notes] Running adversarial helpfulness verification (initial attempt)...")
                log_to_file("ADVERSARIAL HELPFULNESS VERIFICATION: Running on initial note")
                
                try:
                    verification_result = verify_note_helpfulness_adversarial(
                        note_text=clean_note_text,
                        post_text=post_text,
                        context=context,
                        username=username,
                        log_to_file=log_to_file
                    )
                    
                    if verification_result:
                        is_helpful = verification_result.get('is_helpful')
                        is_not_needed = verification_result.get('is_not_needed', False)
                        is_not_misleading = verification_result.get('is_not_misleading', False)
                        rating_category = verification_result.get('rating_category', 'unknown')
                        reasoning = verification_result.get('reasoning', '')
                        improvement_suggestions = verification_result.get('improvement_suggestions', '')
                        improved_note = verification_result.get('improved_note', '')
                        
                        # CRITICAL: Update classification based on verification results
                        # If verification says not_needed, the post doesn't require a note at all
                        # If verification says not_misleading, treat as helpful (note confirms accuracy)
                        # If note confirms accuracy but verification says helpful, it means the post had misleading presentation
                        if is_not_needed:
                            log_to_file(f"CLASSIFICATION OVERRIDE: Verification determined post doesn't need a note (was: {classification}, now: skip)")
                        elif is_not_misleading:
                            # Verification explicitly rated this as 'not_misleading' - treat as helpful
                            log_to_file(f"CLASSIFICATION OVERRIDE: Verification rated as 'not_misleading' - treating as helpful")
                            if classification != "not_misleading":
                                old_classification = classification
                                classification = "not_misleading"
                                log_to_file(f"CLASSIFICATION UPDATED: Changed from '{old_classification}' to '{classification}' based on verification rating")
                            is_helpful = True  # Treat not_misleading as helpful for validation purposes
                        elif is_helpful and classification == "not_misleading":
                            # Note confirms accuracy but is still helpful - this means the post presentation was misleading
                            # Keep it as not_misleading since the factual claims are correct
                            log_to_file(f"CLASSIFICATION CONFIRMED: {classification} (note confirms facts but adds needed context)")
                        elif is_helpful and "misinformed" not in reasoning.lower() and "misleading" not in reasoning.lower():
                            # Verification says helpful but doesn't mention misinformation - might need context, not correction
                            log_to_file(f"CLASSIFICATION REVIEW: Note rated helpful but may be providing context rather than correction")
                        
                        # Reclassify to not_misleading if trigger phrase is detected in verification passes
                        if is_helpful and classification != "not_misleading" and not is_not_misleading:
                            # Check if the current note text contains trigger phrases for not_misleading
                            not_misleading_phrases = [
                                'this post is not misleading',
                                'this information is not misleading',
                                'this is not misleading',
                                'the post is not misleading',
                                'the information is not misleading',
                                'this claim is not misleading',
                                'this statement is not misleading'
                            ]
                            note_lower = clean_note_text.lower()
                            has_trigger_phrase = any(note_lower.startswith(phrase) for phrase in not_misleading_phrases)
                            
                            if has_trigger_phrase:
                                old_classification = classification
                                classification = "not_misleading"
                                log_to_file(f"CLASSIFICATION UPDATED: Changed from '{old_classification}' to '{classification}' based on trigger phrase detection during verification")
                                log_to_file(f"CLASSIFICATION TRIGGER: Note starts with: '{clean_note_text[:50]}...'")
                        
                        if is_not_needed:
                            # Note flagged as not needed - skip this post and mark it
                            post_not_needed = True
                            helpfulness_valid = False
                            helpfulness_details = f"Not needed: {reasoning[:100]}..."
                            log_to_file(f"HELPFULNESS: ✗ SKIP - Note not needed for this post")
                            log_to_file(f"Reasoning: {reasoning}")
                            validation_results.append(("HelpfulnessVerification", False, helpfulness_details))
                            
                            # Mark post as not_needed in cn_written to skip future attempts
                            if not args.dryrun:
                                written_notes[post_id] = {
                                    "not_needed": True,
                                    "not_needed_reason": reasoning,
                                    "timestamp": datetime.datetime.now().isoformat(),
                                    "post_text": post_text
                                }
                                try:
                                    with _atomic_open(COMMUNITY_NOTES_WRITTEN_FILE) as f:
                                        json.dump(written_notes, f, indent=2)
                                    log_to_file(f"Marked post {post_id} as 'not_needed' to skip future evaluations")
                                except Exception as save_error:
                                    log_to_file(f"Error saving not_needed flag: {save_error}")
                        elif is_helpful is None:
                            # Verification inconclusive - block submission
                            helpfulness_valid = False
                            helpfulness_details = f"Verification inconclusive: {rating_category}"
                            log_to_file(f"HELPFULNESS: ✗ FAIL - Verification inconclusive, blocking submission")
                            validation_results.append(("HelpfulnessVerification", False, helpfulness_details))
                        elif is_helpful:
                            helpfulness_valid = True
                            helpfulness_details = f"{rating_category}: {reasoning[:100]}..."
                            log_to_file(f"HELPFULNESS: ✓ PASS - {rating_category}")
                            validation_results.append(("HelpfulnessVerification", True, helpfulness_details))
                        else:
                            helpfulness_valid = False
                            helpfulness_details = f"{rating_category}: {reasoning[:100]}..."
                            log_to_file(f"HELPFULNESS: ✗ FAIL - {rating_category}")
                            log_to_file(f"Reasoning: {reasoning}")
                            if improvement_suggestions:
                                log_to_file(f"Improvement Suggestions: {improvement_suggestions}")
                            validation_results.append(("HelpfulnessVerification", False, helpfulness_details))
                
                except Exception as verify_error:
                    log_to_file(f"ERROR during helpfulness verification: {verify_error}")
                    print(f"[Community Notes] Helpfulness verification error: {verify_error}")
                    # Allow note to proceed on verification error
                    helpfulness_details = f"Verification error: {str(verify_error)}"
                    validation_results.append(("HelpfulnessVerification", True, helpfulness_details))
            elif getattr(args, 'cn_verify_helpfulness', False) and not basic_validations_passed:
                # Helpfulness verification enabled but basic validations failed
                helpfulness_details = "Skipped (fix length/URLs first)"
                validation_results.append(("HelpfulnessVerification", True, helpfulness_details))
                log_to_file(f"HELPFULNESS VERIFICATION: Skipped (basic validations failed)")
            
            # Log all validation results including helpfulness
            log_to_file("FINAL INITIAL VALIDATION RESULTS:")
            for name, passed, details in validation_results:
                status = "✓ PASS" if passed else "✗ FAIL"
                log_to_file(f"  {name}: {status} - {details}")
            
            # Check if any critical validations failed
            failed_validations = [name for name, passed, _ in validation_results if not passed]
            
            # Retry logic if note is too long or fails validation (total tries is retries + 1)
            max_retries = getattr(args, 'cn_max_retries', 2)
            retry_count = 0
            
            # Pre-shuffle model list once for all retries (draw without replacement)
            import random
            secure_random = random.SystemRandom()
            # Name and API only: retries keep each model's default reasoning effort
            retry_model_list = [{"name": m["name"], "api": m["api"]} for m in LOW_TIER_MODELS]
            secure_random.shuffle(retry_model_list)  # Shuffle once, then rotate through this order
            
            # Build conversation history for retries - start with original system prompt and context
            retry_conversation_history = []
            retry_conversation_history.append({
                "role": "assistant",
                "content": original_note_with_attribution
            })
            
            while retry_count <= max_retries and not post_not_needed:
                if failed_validations:
                    log_to_file(f"VALIDATION FAILED: {', '.join(failed_validations)} (attempt {retry_count + 1}/{max_retries + 1})")
                    if retry_count < max_retries:
                        log_to_file("RETRYING: Asking model to fix validation issues...")
                        
                        # Build specific feedback for the model
                        feedback = f"\n\nIMPORTANT: Your previous note failed validation. Here is your previous version:\n\n\"\"\"\n{clean_note_text}\n\"\"\"\n\nIssues to fix:\n"
                        for name, passed, details in validation_results:
                            if not passed:
                                feedback += f"- {name}: {details}\n"
                        
                        feedback += "\nPlease revise the note to address these issues. "
                        if not length_valid:
                            feedback += f"Make the text under 280 effective chars (currently {effective_length}). Do *not* change any of the URLs unless instructed below. URLs count as 1 character in the length calculation. "
                        if not url_valid:
                            feedback += "Use only direct, accessible URLs from authoritative sources which you found in your search results (no search pages, galleries, or broken links). *ONLY* change the URL that didn't pass validation. Remove it or -if there are very few other URLs - replace with another URL from your actual search results. "
                        if not twitter_eval_valid and twitter_claim_score is not None:
                            feedback += f"Twitter's official evaluation scored this note {twitter_claim_score}. Higher is better. Over 0.7 is a good score. The note is too opinionated. Focus on using neutral language rather than making subjective judgments."
                        if not helpfulness_valid and improvement_suggestions:
                            feedback += f"\n\nHELPFULNESS FEEDBACK (from adversarial verification):\n{improvement_suggestions}"
                        if last_retry_no_note:
                            feedback += "\n\nThe previous model judged that no note is needed. Re-check this independently: if the post is misleading, write a sourced note; if it is not, reply NO NOTE NEEDED. "
                        if not helpfulness_valid and improved_note:
                            feedback += f"\n\nSUGGESTED REWRITE (from a multi-model revision; use or adapt it, but keep it accurate, sourced, and within the length limit):\n{improved_note}"
                        # if not harassment_valid:
                        #     feedback += "Use neutral, professional tone - remove inflammatory language. "
                        # if not claim_valid:
                        #     feedback += "State only verifiable facts - avoid speculation words like 'may', 'might', 'could', 'appears', 'seems'. "
                        
                        # Instead of re-running full fact_check pipeline (8 models total),
                        # just re-run a single model with the feedback
                        log_to_file("RETRY: Using single model with full conversation history")
                        
                        # Initialize model clients (only once per retry)
                        xai_client = xai_sdk.Client(api_key=keys.get('XAI_API_KEY'), metadata=(("x-grok-conv-id", "consenseai-grok-cn-retry"),))
                        openai_client = openai.OpenAI(api_key=keys.get('CHATGPT_API_KEY'), base_url="https://api.openai.com/v1")
                        anthropic_client = anthropic.Anthropic(api_key=keys.get('ANTHROPIC_API_KEY'))
                        
                        # Map model names to their clients
                        client_map = {
                            "xai": xai_client,
                            "openai": openai_client,
                            "anthropic": anthropic_client
                        }
                        
                        # Rotate through pre-shuffled model list (no replacement)
                        model_info = retry_model_list[retry_count % len(retry_model_list)]
                        combining_model = {
                            "name": model_info["name"],
                            "client": client_map[model_info["api"]],
                            "api": model_info["api"]
                        }
                        log_to_file(f"RETRY {retry_count + 1}: Using lower-tier model: {combining_model['name']}")
                        
                        # Build comprehensive retry message including full original context
                        retry_system_prompt = {
                            "role": "system",
                            "content": f"You are @ConSenseAI writing Community Notes. {context.get('context_instructions', '')}"
                        }
                        
                        # Rebuild context string (similar to fact_check function)
                        context_str = ""
                        if len(context.get('ancestor_chain', [])) > 0:
                            context_str += "\nThread hierarchy:\n"
                            context_str += build_ancestor_chain(context.get('ancestor_chain', []), from_cache=context.get('from_cache', False))
                        
                        media_str = format_media(context.get('media', []), context.get('ancestor_chain', []))
                        urls_str = format_urls(context.get('ancestor_chain', []))
                        
                        # Build user message with full conversation history
                        retry_user_msg = f"ORIGINAL TASK:\nContext:\n{context_str}\n{media_str}{urls_str}\nTweet to fact-check: {post_text}\n\n"
                        retry_user_msg += f"INITIAL NOTE GENERATED:\n{original_note_with_attribution}\n\n"
                        
                        # Add all prior retry attempts to show iteration history
                        for i, msg in enumerate(retry_conversation_history):
                            if msg['role'] == 'user':
                                retry_user_msg += f"\n--- Validation Feedback (Attempt {i//2 + 1}) ---\n{msg['content']}\n"
                            elif msg['role'] == 'assistant' and i > 0:  # Skip first assistant message (already included)
                                retry_user_msg += f"\n--- Revised Note (Attempt {(i+1)//2}) ---\n{msg['content']}\n"
                        
                        # Add current validation feedback
                        retry_user_msg += f"\n--- CURRENT VALIDATION ISSUES ---\n{feedback}\n\n"
                        
                        # Add score examples if we need better scores
                        # Show 3 high and 2 low examples, cycling through different examples on each retry
                        # Use score-based examples for verification passes to focus on Twitter's scoring criteria
                        if not twitter_eval_valid and twitter_claim_score is not None:
                            # Use retry_count * 3 to skip previously shown examples
                            example_offset = retry_count * 3
                            score_examples = get_score_based_examples(username, num_high=3, num_low=2, offset=example_offset)
                            if score_examples['high_examples'] or score_examples['low_examples']:
                                retry_user_msg += f"\n--- SCORE EXAMPLES (Retry {retry_count + 1}) ---\n"
                                
                                if score_examples['high_examples']:
                                    retry_user_msg += "HIGH-SCORING NOTES (emulate this neutral, fact-based style):\n"
                                    for i, ex in enumerate(score_examples['high_examples'], 1):
                                        retry_user_msg += f"  {i}. Score {ex['score']:.2f}: \"{ex['note']}\"\n"
                                
                                if score_examples['low_examples']:
                                    retry_user_msg += "\nLOW-SCORING NOTES (avoid this opinionated style):\n"
                                    for i, ex in enumerate(score_examples['low_examples'], 1):
                                        retry_user_msg += f"  {i}. Score {ex['score']:.2f}: \"{ex['note']}\"\n"
                                
                                retry_user_msg += "\n"
                        
                        retry_user_msg += ("Please provide a revised note that addresses all validation issues. "
                                           "Reply in exactly this format, with no attribution:\n"
                                           "REASONING: <one or two sentences>\n"
                                           "NOTE: <the full revised note text, including its source URLs>\n"
                                           "CLASSIFICATION: <misinformed_or_potentially_misleading or not_misleading>")
                        
                        # Print full prompt to console for debugging
                        print(f"\n{'='*80}")
                        print(f"FULL RETRY PROMPT TO {combining_model['name']}:")
                        print(f"{'='*80}")
                        print(f"SYSTEM: {retry_system_prompt['content']}")
                        print(f"\nUSER MESSAGE:\n{retry_user_msg}")
                        print(f"{'='*80}\n")
                        
                        # Append this exchange to conversation history
                        # Include the full message with feedback AND examples so they accumulate
                        retry_conversation_history.append({
                            "role": "user",
                            "content": retry_user_msg
                        })
                        
                        # Run the model with full context (disable extended thinking to save tokens)
                        retry_verdict = {}
                        retry_verdict = run_model(retry_system_prompt, retry_user_msg, combining_model, retry_verdict, max_tokens=500, context=context, verbose=False, enable_extended_thinking=False)
                        
                        note_text = retry_verdict.get(combining_model['name'], clean_note_text)
                        
                        # Append model's response to conversation history
                        retry_conversation_history.append({
                            "role": "assistant",
                            "content": note_text
                        })
                        
                        # Parse retry note using mandatory format
                        lines = note_text.split('\n')
                        filtered_lines = [line for line in lines if not (line.strip().startswith('Generated by:') or line.strip().startswith('Combined by:'))]
                        
                        # Parse sections from the mandatory format
                        current_section = None
                        section_lines = {'reasoning': [], 'note': [], 'classification': []}
                        
                        for line in filtered_lines:
                            line_stripped = line.strip()
                            if line_stripped.upper().startswith('REASONING:'):
                                current_section = 'reasoning'
                                remainder = line_stripped[10:].strip()
                                if remainder:
                                    section_lines['reasoning'].append(remainder)
                            elif line_stripped.upper().startswith('NOTE:'):
                                current_section = 'note'
                                remainder = line_stripped[5:].strip()
                                if remainder:
                                    section_lines['note'].append(remainder)
                            elif line_stripped.upper().startswith('CLASSIFICATION:'):
                                current_section = 'classification'
                                remainder = line_stripped[15:].strip()
                                if remainder:
                                    section_lines['classification'].append(remainder)
                            elif current_section and line_stripped:
                                section_lines[current_section].append(line_stripped)
                        
                        retry_reasoning = ' '.join(section_lines['reasoning']).strip()
                        retry_note = ' '.join(section_lines['note']).strip()
                        # Models often reply with just the note text and no headings; the parser
                        # used to read that as an empty note (83% of retries were lost this way).
                        reply_text = '\n'.join(filtered_lines).strip()
                        has_headings = any(section_lines.values())
                        if not retry_note and not has_headings and reply_text and not reply_text.startswith(('Error:', 'Search yielded no useful results')):
                            reply_lines = [l.strip() for l in reply_text.split('\n') if l.strip()]
                            # Drop a lead-in such as "Here is the revised note:"
                            if len(reply_lines) > 1 and reply_lines[0].endswith(':') and 'http' not in reply_lines[0]:
                                reply_lines = reply_lines[1:]
                            retry_note = ' '.join(reply_lines).strip().strip('"').strip()
                            log_to_file("RETRY PARSE: reply had no NOTE: heading, using the whole reply as the note")
                        retry_classification = section_lines['classification'][0].strip() if section_lines['classification'] else ""
                        
                        # Use retry_note as clean_note_text
                        clean_note_text = retry_note
                        
                        log_to_file(f"RETRY PARSED REASONING: {retry_reasoning[:200]}..." if len(retry_reasoning) > 200 else f"RETRY PARSED REASONING: {retry_reasoning}")
                        log_to_file(f"RETRY PARSED NOTE ({len(retry_note)} chars): {retry_note}")
                        log_to_file(f"RETRY PARSED CLASSIFICATION: {retry_classification}")

                        # One cheaper retry model saying no note is needed doesn't end the attempt:
                        # the remaining retries (from other companies) still get a chance.
                        # Only the final attempt's verdict decides the post is a skip.
                        last_retry_no_note = 'no note needed' in retry_note.lower()
                        if last_retry_no_note:
                            log_to_file(f"RETRY: {model_info['name']} judged that no note is needed")
                        
                        # Update classification from parsed CLASSIFICATION section or fallback
                        if retry_classification.lower() in ['not_misleading', 'not misleading']:
                            classification = "not_misleading"
                            log_to_file(f"CLASSIFICATION (RETRY): {classification} (from CLASSIFICATION section)")
                        elif retry_classification.lower() in ['misinformed_or_potentially_misleading', 'misinformed', 'misleading']:
                            classification = "misinformed_or_potentially_misleading"
                            log_to_file(f"CLASSIFICATION (RETRY): {classification} (from CLASSIFICATION section)")
                        else:
                            # Fallback to content-based detection
                            log_to_file(f"WARNING (RETRY): Invalid or missing CLASSIFICATION section, using content-based detection")
                            not_misleading_phrases = [
                                'this post is not misleading',
                                'this information is not misleading',
                                'this is not misleading',
                                'the post is not misleading',
                                'the information is not misleading',
                                'this claim is not misleading',
                                'this statement is not misleading'
                            ]
                            note_lower = clean_note_text.lower()
                            has_trigger_phrase = any(note_lower.startswith(phrase) for phrase in not_misleading_phrases)
                            
                            if has_trigger_phrase:
                                classification = "not_misleading"
                                log_to_file(f"CLASSIFICATION (RETRY FALLBACK): {classification} (note states post is not misleading)")
                            else:
                                classification = "misinformed_or_potentially_misleading"
                                log_to_file(f"CLASSIFICATION (RETRY FALLBACK): {classification} (note appears to correct misinformation)")
                        
                        # Replace or drop cited pages the bot can't read (see repair_note_links)
                        clean_note_text, link_repair_summary, unreadable_links = repair_note_links(clean_note_text, log_to_file)
                        urls_in_note = url_pattern.findall(clean_note_text)
                        text_without_urls = url_pattern.sub('', clean_note_text)
                        effective_length = len(text_without_urls) + len(urls_in_note)
                        
                        # Re-run validations
                        validation_results = []
                        length_valid = effective_length <= 280
                        validation_results.append(("Length", length_valid, f"{effective_length}/280 chars" if length_valid else f"{effective_length}/280 chars - TOO LONG"))
                        
                        url_valid, url_details = validate_url_validity(clean_note_text)
                        if not url_valid and unreadable_links:
                            url_details += (" | Unreadable links - replace each with a different, readable page that supports the same claim"
                                            " (and update any outlet named in the text): "
                                            + "; ".join(f"{u} ({why})" for u, why in unreadable_links.items()))
                        validation_results.append(("UrlValidity", url_valid, url_details))
                        
                        # Re-run Twitter evaluation - call regardless of other validation results
                        twitter_eval_valid = False  # Default to False - must get valid score to pass
                        twitter_eval_details = "Not yet evaluated"
                        twitter_claim_score = None
                        
                        # Check if score validation is disabled via command line flag
                        skip_score_check = getattr(args, 'cn_skip_score_check', False)
                        
                        # Retry API call up to 3 times on connection errors
                        if True:  # Always call API for logging
                            max_api_retries = 3
                            for api_attempt in range(max_api_retries):
                                try:
                                    eval_payload = {
                                        "note_text": clean_note_text,
                                        "post_id": post_id
                                    }
                                    
                                    eval_response = oauth.post(
                                        "https://api.x.com/2/evaluate_note",
                                        json=eval_payload
                                    )
                                    
                                    if eval_response.status_code == 200:
                                        eval_data = eval_response.json()
                                        if 'data' in eval_data and 'claim_opinion_score' in eval_data['data']:
                                            twitter_claim_score = eval_data['data']['claim_opinion_score']
                                            
                                            # Use dynamic threshold based on rolling score distribution
                                            should_reject, rejection_reason = should_reject_score(username, twitter_claim_score)
                                            
                                            if skip_score_check and twitter_claim_score < CN_LOW_SCORE_THRESHOLD:
                                                # Low-scored notes are rated helpful far less often, and each one uses a daily
                                                # writing slot, so they are rejected even when the score check is skipped.
                                                twitter_eval_valid = False
                                                twitter_eval_details = f"Score: {twitter_claim_score:.3f} → Low (REJECTED: Low-scored notes are not submitted)"
                                            elif skip_score_check:
                                                # Auto-pass Medium/High scores but log the score prediction
                                                twitter_eval_valid = True
                                                twitter_eval_details = f"{rejection_reason} (auto-passed via --cn_skip_score_check)"
                                            elif should_reject:
                                                twitter_eval_valid = False
                                                twitter_eval_details = rejection_reason
                                            else:
                                                twitter_eval_valid = True
                                                twitter_eval_details = rejection_reason
                                            break  # Success - exit retry loop
                                        else:
                                            twitter_eval_valid = False
                                            twitter_eval_details = "API returned no score - note may not be scoreable"
                                            break  # Don't retry - this is a real response
                                    else:
                                        # API error - could be temporary, retry
                                        if api_attempt < max_api_retries - 1:
                                            log_to_file(f"RETRY: TWITTER EVALUATE API ERROR: HTTP {eval_response.status_code} - retrying API call ({api_attempt + 1}/{max_api_retries})")
                                            time.sleep(2)
                                            continue
                                        else:
                                            twitter_eval_valid = False
                                            twitter_eval_details = f"API error: HTTP {eval_response.status_code} after {max_api_retries} attempts"
                                except Exception as eval_error:
                                    # Connection error - retry if we have attempts left
                                    if api_attempt < max_api_retries - 1:
                                        log_to_file(f"RETRY: TWITTER EVALUATE API EXCEPTION: {eval_error} - retrying API call ({api_attempt + 1}/{max_api_retries})")
                                        time.sleep(2)
                                        continue
                                    else:
                                        twitter_eval_valid = False
                                        twitter_eval_details = f"API connection failed after {max_api_retries} attempts: {str(eval_error)}"
                        
                        if satire_handle(post.author_id):
                            # In-character notes on satire accounts score low on neutrality by design: never reject them for it.
                            twitter_eval_valid = True
                            twitter_eval_details = f"{twitter_eval_details} (score check skipped: satire account @{satire_handle(post.author_id)})"
                        validation_results.append(("TwitterEvaluate", twitter_eval_valid, twitter_eval_details))
                        
                        # harassment_valid, harassment_details = validate_harassment_abuse(clean_note_text)
                        # validation_results.append(("HarassmentAbuse", harassment_valid, harassment_details))
                        
                        # claim_valid, claim_details = validate_claim_opinion(clean_note_text)
                        # validation_results.append(("ClaimOpinion", claim_valid, claim_details))
                        
                        log_to_file(f"RETRY RESULT:")
                        log_to_file(clean_note_text)
                        
                        # Run helpfulness verification on retry if basic validations now pass
                        basic_validations_passed = length_valid and url_valid
                        
                        # Adversarial Helpfulness Verification (if enabled via --cn_verify_helpfulness)
                        # Only run if basic validations pass to avoid wasting API calls
                        if getattr(args, 'cn_verify_helpfulness', False) and basic_validations_passed:
                            print(f"[Community Notes] Running adversarial helpfulness verification (retry {retry_count + 1})...")
                            log_to_file(f"ADVERSARIAL HELPFULNESS VERIFICATION: Running on retry {retry_count + 1}")
                            
                            try:
                                verification_result = verify_note_helpfulness_adversarial(
                                    note_text=clean_note_text,
                                    post_text=post_text,
                                    context=context,
                                    username=username,
                                    log_to_file=log_to_file
                                )
                                
                                if verification_result:
                                    is_helpful = verification_result.get('is_helpful')
                                    is_not_needed = verification_result.get('is_not_needed', False)
                                    rating_category = verification_result.get('rating_category', 'unknown')
                                    reasoning = verification_result.get('reasoning', '')
                                    improvement_suggestions = verification_result.get('improvement_suggestions', '')
                                    improved_note = verification_result.get('improved_note', '')
                                    
                                    if is_not_needed:
                                        # Note flagged as not needed - skip this post and mark it
                                        post_not_needed = True
                                        helpfulness_valid = False
                                        helpfulness_details = f"Not needed: {reasoning[:100]}..."
                                        log_to_file(f"HELPFULNESS: ✗ SKIP - Note not needed for this post (retry {retry_count + 1})")
                                        log_to_file(f"Reasoning: {reasoning}")
                                        validation_results.append(("HelpfulnessVerification", False, helpfulness_details))
                                        
                                        # Mark post as not_needed in cn_written to skip future attempts
                                        if not args.dryrun:
                                            written_notes[post_id] = {
                                                "not_needed": True,
                                                "not_needed_reason": reasoning,
                                                "timestamp": datetime.datetime.now().isoformat(),
                                                "post_text": post_text
                                            }
                                            try:
                                                with _atomic_open(COMMUNITY_NOTES_WRITTEN_FILE) as f:
                                                    json.dump(written_notes, f, indent=2)
                                                log_to_file(f"Marked post {post_id} as 'not_needed' to skip future evaluations")
                                            except Exception as save_error:
                                                log_to_file(f"Error saving not_needed flag: {save_error}")
                                        # Break retry loop - no point retrying if not needed
                                        break
                                    elif is_helpful is None:
                                        # Verification inconclusive - block submission
                                        helpfulness_valid = False
                                        helpfulness_details = f"Verification inconclusive: {rating_category}"
                                        log_to_file(f"HELPFULNESS: ✗ FAIL - Verification inconclusive (retry {retry_count + 1})")
                                        validation_results.append(("HelpfulnessVerification", False, helpfulness_details))
                                    elif is_helpful:
                                        helpfulness_valid = True
                                        helpfulness_details = f"{rating_category}: {reasoning[:100]}..."
                                        log_to_file(f"HELPFULNESS: ✓ PASS - {rating_category}")
                                        validation_results.append(("HelpfulnessVerification", True, helpfulness_details))
                                    else:
                                        helpfulness_valid = False
                                        helpfulness_details = f"{rating_category}: {reasoning[:100]}..."
                                        log_to_file(f"HELPFULNESS: ✗ FAIL - {rating_category}")
                                        log_to_file(f"Reasoning: {reasoning}")
                                        if improvement_suggestions:
                                            log_to_file(f"Improvement Suggestions: {improvement_suggestions}")
                                        if improved_note:
                                            log_to_file(f"Improved Note Generated: {improved_note}")
                                        validation_results.append(("HelpfulnessVerification", False, helpfulness_details))
                                        
                                        # If improved note was generated, could trigger another retry
                                        # But for now, just mark as failed and let normal retry logic handle it
                            
                            except Exception as verify_error:
                                log_to_file(f"ERROR during helpfulness verification: {verify_error}")
                                print(f"[Community Notes] Helpfulness verification error: {verify_error}")
                                # Allow note to proceed on verification error
                                helpfulness_details = f"Verification error: {str(verify_error)}"
                                validation_results.append(("HelpfulnessVerification", True, helpfulness_details))
                        elif getattr(args, 'cn_verify_helpfulness', False) and not basic_validations_passed:
                            # Helpfulness verification enabled but basic validations still failing
                            helpfulness_details = "Skipped (fix length/URLs first)"
                            validation_results.append(("HelpfulnessVerification", True, helpfulness_details))
                            log_to_file(f"HELPFULNESS VERIFICATION: Skipped (basic validations still failing)")
                        
                        if last_retry_no_note:
                            # Never submit a 'NO NOTE NEEDED' reply as a note, even if it happens to include a URL
                            validation_results.append(("NoNoteNeeded", False, "Retry model judged that no note is needed"))

                        log_to_file("RETRY VALIDATION RESULTS:")
                        for name, passed, details in validation_results:
                            status = "✓ PASS" if passed else "✗ FAIL"
                            log_to_file(f"  {name}: {status} - {details}")
                        
                        failed_validations = [name for name, passed, _ in validation_results if not passed]
                        retry_count += 1
                    else:
                        log_to_file("VALIDATION: Note still fails validation after retry, skipping submission")
                        break
                else:
                    # Note passes all validations
                    log_to_file(f"VALIDATION: ALL CHECKS PASSED")
                    break
            
            # The verifier, or the final retry, decided the post doesn't need a note: a skip, not a failure
            if post_not_needed or (failed_validations and last_retry_no_note):
                log_to_file("SUBMISSION: SKIPPED (no note needed)")
                log_to_file("")
                posts_not_needing_notes += 1
                continue

            # Skip submission if validation failed after retries
            if failed_validations:
                log_to_file(f"SUBMISSION: SKIPPED (validation failed: {', '.join(failed_validations)})")
                log_to_file("")
                posts_failed_generation += 1
                continue
            
            # Check writing limit BEFORE attempting submission to avoid Twitter API rejection
            if not args.dryrun and not test_mode:
                # Calculate current writing limit based on performance
                wl_metrics = calculate_writing_limit(written_notes, username)
                current_limit = wl_metrics['WL']
                
                # Count notes written in last 24 hours (production notes only)
                now = datetime.datetime.now()
                twenty_four_hours_ago = now - datetime.timedelta(hours=24)
                notes_last_24h = 0
                for pid, note_data in written_notes.items():
                    if isinstance(note_data, dict) and note_data.get('note') and not note_data.get('test_mode', False) and not note_data.get('not_needed', False):
                        try:
                            note_time = datetime.datetime.fromisoformat(note_data['timestamp'])
                            if note_time >= twenty_four_hours_ago:
                                notes_last_24h += 1
                        except:
                            pass
                
                log_to_file(f"PRE-SUBMISSION LIMIT CHECK: {notes_last_24h}/{current_limit} notes written in last 24 hours")
                print(f"[Community Notes] Pre-submission limit check: {notes_last_24h}/{current_limit} notes in last 24h")
                
                if notes_last_24h >= current_limit:
                    log_to_file(f"WRITING LIMIT REACHED: Skipping submission and stopping CN processing (limit applies to 24-hour rolling window)")
                    print(f"[Community Notes] Daily writing limit reached ({current_limit}). Stopping processing.")
                    stopped_at_limit = True
                    break  # Exit the main processing loop
            
            # Prepare note submission using Twitter API v2
            # Community Notes API endpoint: POST /2/notes
            # Use the classification determined earlier based on note content
            note_payload = {
                "test_mode": test_mode,
                "post_id": post_id,
                "info": {
                    "text": clean_note_text,
                    "classification": classification,  # Use the classification set earlier (not_misleading or misinformed_or_potentially_misleading)
                    "misleading_tags": ["missing_important_context"],
                    "trustworthy_sources": True
                }
            }
            
            # LOG CLASSIFICATION AT SUBMISSION
            log_to_file(f"API PAYLOAD CLASSIFICATION: {classification}")
            log_to_file(f"API PAYLOAD TEXT (first 100 chars): {clean_note_text[:100]}...")
            
            # In global dry run mode, just log the note
            # But if only test_mode is true, we should still submit (as a test note)
            if args.dryrun:
                print(f"[Community Notes DRY RUN] Would submit note for {post_id}:")
                print(f"  Note text: {clean_note_text}")
                print(f"  Payload: {json.dumps(note_payload, indent=2)}")
                log_to_file("SUBMISSION: DRY RUN (would submit)")
                log_to_file(f"PAYLOAD: {json.dumps(note_payload, indent=2)}")
            else:
                try:
                    # Submit the note using Twitter API v2 with OAuth 1.0a (CN project keys)
                    cn_api_key = keys.get('CN_XAPI_key') or keys.get('XAPI_key')
                    cn_api_secret = keys.get('CN_XAPI_secret') or keys.get('XAPI_secret')
                    cn_access_token = keys.get('CN_access_token') or keys.get('access_token')
                    cn_access_secret = keys.get('CN_access_token_secret') or keys.get('access_token_secret')
                    
                    oauth_submit = OAuth1Session(
                        client_key=cn_api_key,
                        client_secret=cn_api_secret,
                        resource_owner_key=cn_access_token,
                        resource_owner_secret=cn_access_secret
                    )
                    
                    submit_response = oauth_submit.post(
                        "https://api.twitter.com/2/notes",
                        json=note_payload
                    )
                    
                    if submit_response.status_code in [200, 201]:
                        print(f"[Community Notes] Successfully submitted note for {post_id}")
                        print(f"  Note text: {clean_note_text}")
                        log_to_file(f"SUBMISSION: SUCCESS (HTTP {submit_response.status_code})")
                        log_to_file(f"RESPONSE: {submit_response.text}")
                        
                        # Log score distribution (scores are saved in cn_written file)
                        if twitter_claim_score is not None:
                            dist = get_score_distribution(username)
                            log_to_file(f"SCORE TRACKING: Score {twitter_claim_score} will be saved with note")
                            log_to_file(f"CURRENT DISTRIBUTION: High={dist['high_pct']:.1f}%, Medium={dist['medium_pct']:.1f}%, Low={dist['low_pct']:.1f}% (n={dist['count']})")
                        
                        # Retrieve the submitted note to verify score bucket
                        try:
                            import time
                            time.sleep(2)  # Brief delay to allow Twitter to process the note
                            
                            verify_response = oauth_submit.get(
                                "https://api.x.com/2/notes/search/notes_written",
                                params={
                                    "test_mode": str(test_mode).lower(),
                                    "max_results": 10,
                                    "note.fields": "id,info,status,test_result"
                                }
                            )
                            
                            if verify_response.status_code == 200:
                                verify_data = verify_response.json()
                                
                                # Note: test_result may not be present immediately after submission
                                # Twitter needs time to evaluate notes - check end-of-run report for scores
                                
                                # Find our note by post_id
                                if 'data' in verify_data:
                                    for note in verify_data['data']:
                                        note_info = note.get('info', {})
                                        if note_info.get('post_id') == post_id:
                                            
                                            # Extract and process test_result data
                                            if 'test_result' in note and 'evaluation_outcome' in note['test_result']:
                                                evaluation_outcomes = note['test_result']['evaluation_outcome']
                                                
                                                # Build score bucket summary
                                                score_summary = {}
                                                for outcome in evaluation_outcomes:
                                                    evaluator_type = outcome.get('evaluator_type', 'unknown')
                                                    score_bucket = outcome.get('evaluator_score_bucket', 'unknown')
                                                    score_summary[evaluator_type] = score_bucket
                                                
                                                print(f"[Community Notes] Note verification:")
                                                print(f"  HarassmentAbuse: {score_summary.get('HarassmentAbuse', 'N/A')}")
                                                print(f"  UrlValidity: {score_summary.get('UrlValidity', 'N/A')}")
                                                print(f"  ClaimOpinion: {score_summary.get('ClaimOpinion', 'N/A')}")
                                                
                                                log_to_file(f"SCORE BUCKETS:")
                                                log_to_file(f"  HarassmentAbuse: {score_summary.get('HarassmentAbuse', 'N/A')}")
                                                log_to_file(f"  UrlValidity: {score_summary.get('UrlValidity', 'N/A')}")
                                                log_to_file(f"  ClaimOpinion: {score_summary.get('ClaimOpinion', 'N/A')}")
                                                log_to_file(f"ORIGINAL CLAIM/OPINION SCORE: {twitter_claim_score if 'twitter_claim_score' in locals() else 'N/A'}")
                                            break
                            else:
                                log_to_file(f"VERIFICATION FAILED: HTTP {verify_response.status_code} - {verify_response.text}")
                        except Exception as verify_error:
                            log_to_file(f"VERIFICATION EXCEPTION: {verify_error}")
                    elif submit_response.status_code == 403 and "already created a note" in submit_response.text:
                        # Twitter says we already submitted a note for this post - sync our local tracking
                        print(f"[Community Notes] Note already exists on Twitter for {post_id} - syncing local tracking")
                        log_to_file(f"SUBMISSION: SKIPPED (HTTP 403 - note already exists on Twitter)")
                        log_to_file(f"ERROR RESPONSE: {submit_response.text}")
                        # Record this so we don't try again
                        written_notes[post_id] = {
                            "note": clean_note_text,
                            "post_text": post_text,
                            "test_mode": test_mode,
                            "timestamp": datetime.datetime.now().isoformat(),
                            "status": "already_exists_on_twitter",
                            "score": twitter_claim_score if 'twitter_claim_score' in locals() else None,
                            "twitter_rating_status": "needs_more_ratings"  # Default status for new notes
                        }
                        notes_written += 1
                        continue
                    elif submit_response.status_code == 403 and "number of ai api notes on this post has reached limit" in submit_response.text.lower():
                        # X caps how many AI-written notes a post can have. This isn't our error:
                        # record the post so later runs skip it, without a note text so it
                        # doesn't count toward the daily writing limit or pacing.
                        print(f"[Community Notes] Post {post_id} already has the maximum number of AI notes - skipping")
                        log_to_file(f"SUBMISSION: SKIPPED (HTTP 403 - post already has the maximum number of AI notes)")
                        log_to_file(f"ERROR RESPONSE: {submit_response.text}")
                        if not args.dryrun:
                            written_notes[post_id] = {
                                "ai_note_limit_reached": True,
                                "unsubmitted_note": clean_note_text,
                                "timestamp": datetime.datetime.now().isoformat(),
                                "post_text": post_text
                            }
                            try:
                                with _atomic_open(COMMUNITY_NOTES_WRITTEN_FILE) as f:
                                    json.dump(written_notes, f, indent=2)
                            except Exception as save_error:
                                log_to_file(f"Error saving AI-note-limit flag: {save_error}")
                        posts_ai_note_limit += 1
                        continue
                    elif submit_response.status_code == 403 and "daily limit" in submit_response.text.lower():
                        # Daily limit reached - stop processing to avoid wasting tokens
                        print(f"[Community Notes] DAILY LIMIT REACHED - stopping processing to save tokens")
                        log_to_file(f"SUBMISSION: STOPPED (HTTP 403 - daily limit reached)")
                        log_to_file(f"ERROR RESPONSE: {submit_response.text}")
                        posts_failed_generation += 1
                        break  # Exit the for loop
                    else:
                        print(f"[Community Notes] Error submitting note for {post_id}: HTTP {submit_response.status_code}")
                        print(f"  Response: {submit_response.text}")
                        log_to_file(f"SUBMISSION: FAILED (HTTP {submit_response.status_code})")
                        log_to_file(f"ERROR RESPONSE: {submit_response.text}")
                        posts_failed_generation += 1
                        continue
                    
                except Exception as e:
                    print(f"[Community Notes] Error submitting note for {post_id}: {e}")
                    log_to_file(f"SUBMISSION: EXCEPTION - {e}")
                    import traceback
                    log_to_file(traceback.format_exc())
                    posts_failed_generation += 1
                    continue
            
            # Only record notes that were actually submitted (not dry run)
            if not args.dryrun:
                written_notes[post_id] = {
                    "note": clean_note_text,
                    "post_text": post_text,
                    "test_mode": test_mode,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "conversation_id": conv_id,  # Track which conversation this belongs to
                    "score": twitter_claim_score if 'twitter_claim_score' in locals() else None,
                    "twitter_rating_status": "needs_more_ratings"  # Default status for new notes
                }
                notes_written += 1
                
                # Save Community Note to bot_tweets for reflection tracking
                # Use a special CN prefix to distinguish from regular tweets
                cn_tracking_id = f"cn_{post_id}"
                save_bot_tweet(cn_tracking_id, clean_note_text)
                log_to_file(f"TRACKING: Saved note to bot_tweets.json as {cn_tracking_id}")
                
                # Save after each successful submission for real-time tracking
                try:
                    with _atomic_open(COMMUNITY_NOTES_WRITTEN_FILE) as f:
                        json.dump(written_notes, f, indent=2)
                    print(f"[Community Notes] Updated tracking file: {len(written_notes)} total processed posts")
                    log_to_file(f"TRACKING: Updated {COMMUNITY_NOTES_WRITTEN_FILE} with {len(written_notes)} entries")
                except Exception as save_error:
                    print(f"[Community Notes] Error saving tracking file after post {post_id}: {save_error}")
                    log_to_file(f"TRACKING ERROR: Failed to save file - {save_error}")
            
        except Exception as e:
            print(f"[Community Notes] Error processing post {post_id}: {e}")
            log_to_file(f"ERROR: Exception during processing - {e}")
            import traceback
            log_to_file(traceback.format_exc())
            traceback.print_exc()
            posts_failed_generation += 1
            continue
    
    # Save written notes record
    log_to_file("\n" + "=" * 80)
    log_to_file(f"RUN COMPLETE: Processed {len(posts)} eligible posts")
    log_to_file(f"  - Notes written/submitted: {notes_written}")
    log_to_file(f"  - Posts not needing notes: {posts_not_needing_notes}")
    log_to_file(f"  - Posts skipped (already processed): {posts_skipped_already_written}")
    log_to_file(f"  - Posts skipped (already at X's limit of AI notes): {posts_ai_note_limit}")
    log_to_file(f"  - Failed generations: {posts_failed_generation}")
    log_to_file(f"  - Stopped at daily writing limit: {'yes' if stopped_at_limit else 'no'}")
    log_to_file("=" * 80 + "\n")
    
    # Generate end-of-run verification report (production mode only)
    rating_status_counts = None  # Will be populated if verification succeeds
    if not test_mode and not args.dryrun:
        try:
            # Count how many production notes are stored locally
            production_notes_count = sum(1 for note_data in written_notes.values() 
                                        if isinstance(note_data, dict) and note_data.get('test_mode') == False)
            
            if production_notes_count == 0:
                print(f"[Community Notes] No production notes to verify (all notes are in test mode)")
            else:
                # Pause to allow Twitter to process recent submissions
                print(f"[Community Notes] Pausing 10 seconds before end-of-run report...")
                time.sleep(10)
                
                log_to_file("\n" + "=" * 80)
                log_to_file("END-OF-RUN VERIFICATION REPORT (ratings already refreshed at start)")
                log_to_file("=" * 80)
                print(f"[Community Notes] Generating end-of-run report for {production_notes_count} production notes...")
            
                # Re-establish OAuth session for verification
                cn_api_key = keys.get('CN_XAPI_key') or keys.get('XAPI_key')
                cn_api_secret = keys.get('CN_XAPI_secret') or keys.get('XAPI_secret')
                cn_access_token = keys.get('CN_access_token') or keys.get('access_token')
                cn_access_secret = keys.get('CN_access_token_secret') or keys.get('access_token_secret')
                
                oauth_verify = OAuth1Session(
                    client_key=cn_api_key,
                    client_secret=cn_api_secret,
                    resource_owner_key=cn_access_token,
                    resource_owner_secret=cn_access_secret
                )
                
                verify_response = oauth_verify.get(
                    "https://api.x.com/2/notes/search/notes_written",
                    params={
                        "test_mode": "false",  # Always fetch production notes
                        "max_results": 100,  # Fetch up to 100 production notes for accurate metrics
                        "note.fields": "id,info,status,test_result"
                    }
                )
                
                if verify_response.status_code == 200:
                    verify_data = verify_response.json()
                    
                    if 'data' in verify_data:
                        # Count rating statuses
                        rating_status_counts = {}
                        
                        # Track individual note details for saving to local data
                        note_details = []
                        
                        for note in verify_data['data']:
                            note_info = note.get('info', {})
                            post_id = note_info.get('post_id', 'unknown')
                            note_text = note_info.get('text', '')[:100] + '...' if len(note_info.get('text', '')) > 100 else note_info.get('text', '')
                            
                            # Get rating status from status field (production mode)
                            status = note.get('status', 'N/A')
                            
                            # Count rating statuses
                            if status not in rating_status_counts:
                                rating_status_counts[status] = 0
                            rating_status_counts[status] += 1
                            
                            # Get score buckets from test_result field (for detailed logging)
                            scores = {}
                            if 'test_result' in note and 'evaluation_outcome' in note['test_result']:
                                for outcome in note['test_result']['evaluation_outcome']:
                                    evaluator_type = outcome.get('evaluator_type', '')
                                    score_bucket = outcome.get('evaluator_score_bucket', '')
                                    scores[evaluator_type] = score_bucket
                            
                            note_details.append({
                                'post_id': post_id,
                                'text': note_text,
                                'status': status,
                                'scores': scores
                            })
                        
                        # Update local cn_written file with Twitter-assigned status (production mode only)
                        if not test_mode:
                            updated_count = 0
                            for detail in note_details:
                                post_id = detail['post_id']
                                if post_id in written_notes:
                                    # Save the rating status from production mode
                                    written_notes[post_id]['twitter_rating_status'] = detail['status']
                                    # Also save test_result buckets if available (for reference)
                                    if detail['scores']:
                                        written_notes[post_id]['twitter_test_result_buckets'] = detail['scores']
                                    updated_count += 1
                            
                            if updated_count > 0:
                                try:
                                    with _atomic_open(COMMUNITY_NOTES_WRITTEN_FILE) as f:
                                        json.dump(written_notes, f, indent=2)
                                    log_to_file(f"\nUPDATED LOCAL DATA: Saved Twitter-assigned rating status for {updated_count} notes")
                                    print(f"[Community Notes] Updated {updated_count} notes with Twitter-assigned rating status")
                                except Exception as save_error:
                                    log_to_file(f"ERROR SAVING UPDATED STATUS: {save_error}")
                        
                        # Log aggregate rating status summary
                        log_to_file(f"\nRATING STATUS SUMMARY ({len(verify_data['data'])} notes retrieved):")
                        for status, count in sorted(rating_status_counts.items()):
                            log_to_file(f"  {status}: {count}")
                        
                        # Calculate and log writing limit metrics
                        try:
                            wl_metrics = calculate_writing_limit(written_notes, username)
                            log_to_file(f"\nWRITING LIMIT CALCULATION:")
                            log_to_file(f"  Total Notes (T): {wl_metrics['T']}")
                            log_to_file(f"  NH_5 (CRNH in last 5 non-NMR): {wl_metrics['NH_5']}")
                            log_to_file(f"  NH_10 (CRNH in last 10 non-NMR): {wl_metrics['NH_10']}")
                            log_to_file(f"  HR_R (Recent hit rate, last 20): {wl_metrics['HR_R']:.3f}")
                            log_to_file(f"  HR_L (Long-term hit rate, last 100): {wl_metrics['HR_L']:.3f}")
                            log_to_file(f"  DN_30 (Avg daily notes, 30 days): {wl_metrics['DN_30']:.2f}")
                            if wl_metrics['WL_L'] is not None:
                                log_to_file(f"  WL_L (Internal limit): {wl_metrics['WL_L']:.2f}")
                            log_to_file(f"  WL (Daily Writing Limit): {wl_metrics['WL']}")
                            
                            # Print to console
                            print(f"\n[Community Notes] Writing Limit Metrics:")
                            print(f"  - Total Notes: {wl_metrics['T']}")
                            print(f"  - Recent Hit Rate (HR_R): {wl_metrics['HR_R']:.1%}")
                            print(f"  - Long-term Hit Rate (HR_L): {wl_metrics['HR_L']:.1%}")
                            print(f"  - Daily Writing Limit (WL): {wl_metrics['WL']}")
                        except Exception as wl_error:
                            log_to_file(f"\nWRITING LIMIT CALCULATION ERROR: {wl_error}")
                            import traceback
                            log_to_file(traceback.format_exc())
                        
                        # Print simplified summary to console (matching run complete report style)
                        print(f"\n[Community Notes] Verification Report ({len(verify_data['data'])} notes):")
                        for status, count in sorted(rating_status_counts.items()):
                            print(f"  - {status}: {count}")
                    else:
                        log_to_file("No notes data in verification response")
                else:
                    log_to_file(f"FINAL VERIFICATION FAILED: HTTP {verify_response.status_code} - {verify_response.text}")
                
                log_to_file("=" * 80 + "\n")
        except Exception as verify_error:
            log_to_file(f"END-OF-RUN VERIFICATION ERROR: {verify_error}")
            import traceback
            log_to_file(traceback.format_exc())
    
    try:
        with _atomic_open(COMMUNITY_NOTES_WRITTEN_FILE) as f:
            json.dump(written_notes, f, indent=2)
        print(f"[Community Notes] Saved record of {len(written_notes)} processed posts")
    except Exception as e:
        print(f"[Community Notes] Error saving written notes file: {e}")
    
    # Update last check timestamp
    try:
        with _atomic_open(COMMUNITY_NOTES_LAST_CHECK_FILE) as f:
            f.write(datetime.datetime.now().isoformat())
    except Exception as e:
        print(f"[Community Notes] Error saving last check file: {e}")
    
    print(f"[Community Notes] Completed: Processed {len(posts)} eligible posts")
    print(f"  - Notes written/submitted: {notes_written}")
    print(f"  - Posts not needing notes: {posts_not_needing_notes}")
    print(f"  - Posts skipped (already processed): {posts_skipped_already_written}")
    print(f"  - Posts skipped (already at X's limit of AI notes): {posts_ai_note_limit}")
    print(f"  - Failed generations: {posts_failed_generation}")
    print(f"  - Stopped at daily writing limit: {'yes' if stopped_at_limit else 'no'}")
    print(f"[Community Notes] Full log saved to {log_filename}")
    
    # Tweet summary when in production mode (test_mode=False)
    if notes_written > 0 and not test_mode and not args.dryrun:
        try:
            # Get wl_metrics if available from verification
            wl_metrics_for_tweet = None
            if rating_status_counts:
                try:
                    wl_metrics_for_tweet = calculate_writing_limit(written_notes, username)
                except:
                    pass
            
            tweet_community_notes_summary(
                notes_written=notes_written,
                posts_not_needing_notes=posts_not_needing_notes,
                posts_skipped=posts_skipped_already_written,
                posts_failed=posts_failed_generation,
                log_filename=log_filename,
                cn_on_reflection=args.cn_on_reflection,
                post_interval=args.post_interval,
                cn_max_results=args.cn_max_results,
                rating_status_counts=rating_status_counts,
                wl_metrics=wl_metrics_for_tweet,
                posts_found=len(posts),
                stopped_at_limit=stopped_at_limit,
                cn_smart_reflection=getattr(args, 'cn_smart_reflection', False)
            )
        except Exception as tweet_error:
            print(f"[Community Notes] Warning: Could not post summary tweet: {tweet_error}")
            log_to_file(f"ERROR POSTING SUMMARY TWEET: {tweet_error}")
    
    return notes_written

CN_CHECK_INTERVAL_MINUTES = 150  # How often to look for notes while under the daily writing limit


def read_last_cn_check_time():
    """When the last Community Notes run finished (epoch seconds), from the file each run
    writes at its end, so a restart doesn't reset the wait. None if unknown."""
    try:
        with open(COMMUNITY_NOTES_LAST_CHECK_FILE, 'r') as f:
            ts = datetime.datetime.fromisoformat(f.read().strip()).timestamp()
        return min(ts, time.time())
    except Exception:
        return None


def calculate_smart_cn_reflection_interval(username, base_interval_minutes=3):
    """
    Calculate optimal wait time for CN reflection cycles to hit daily writing limit.
    
    This function analyzes the daily writing limit (WL), notes written today, 
    and the average rate of notes per cycle to dynamically adjust reflection timing.
    
    Args:
        username: Bot username for accessing cn_written file
        base_interval_minutes: Base interval between reflection cycles (default 3 minutes)
    
    Returns:
        float: Recommended wait time in minutes before next CN reflection cycle
    """
    from datetime import datetime, timedelta
    import json
    import os
    
    try:
        # Load written notes
        cn_written_file = f'cn_written_{username}.json'
        if not os.path.exists(cn_written_file):
            print(f"[CN Smart Reflection] No cn_written file found, using base interval: {base_interval_minutes} min")
            return base_interval_minutes
        
        with open(cn_written_file, 'r') as f:
            written_notes = json.load(f)
        
        # Calculate writing limit (WL) - this is our daily target
        try:
            # Import the calculate_writing_limit function from within fetch_and_process_community_notes scope
            # Since it's nested, we'll re-implement it here with the same logic
            import math
            
            all_notes = []
            for post_id, data in written_notes.items():
                if isinstance(data, dict) and data.get('note') is not None and not data.get('test_mode', False) and not data.get('not_needed', False):
                    status = data.get('twitter_rating_status', 'needs_more_ratings')
                    timestamp = data.get('timestamp', '')
                    all_notes.append({
                        'post_id': post_id,
                        'status': status,
                        'timestamp': timestamp
                    })
            
            # Sort by timestamp (most recent first)
            all_notes.sort(key=lambda x: x['timestamp'], reverse=True)
            
            T = len(all_notes)  # Total notes written
            
            # Get non-NMR notes (for NH calculations)
            non_nmr_notes = [n for n in all_notes if n['status'] != 'needs_more_ratings']
            
            # NH_5: Number of CRNH in last 5 non-NMR notes
            NH_5 = sum(1 for n in non_nmr_notes[:5] if n['status'] == 'currently_rated_not_helpful')
            
            # NH_10: Number of CRNH in last 10 non-NMR notes
            NH_10 = sum(1 for n in non_nmr_notes[:10] if n['status'] == 'currently_rated_not_helpful')
            
            # Calculate hit rates
            def calc_hit_rate(notes):
                if not notes:
                    return 0.0
                crh = sum(1 for n in notes if n['status'] == 'currently_rated_helpful')
                crnh = sum(1 for n in notes if n['status'] == 'currently_rated_not_helpful')
                return (crh - crnh) / len(notes) if len(notes) > 0 else 0.0
            
            HR_R = calc_hit_rate(all_notes[:20])  # Recent hit rate (last 20)
            HR_L = calc_hit_rate(all_notes[:100])  # Long-term hit rate (last 100)
            
            # DN_30: Average daily notes in last 30 days
            now = datetime.now()
            thirty_days_ago = now - timedelta(days=30)
            recent_notes = []
            for note in all_notes:
                try:
                    note_time = datetime.fromisoformat(note['timestamp'])
                    if note_time >= thirty_days_ago:
                        recent_notes.append(note)
                except:
                    pass
            DN_30 = len(recent_notes) / 30.0 if recent_notes else 0.0
            
            # Calculate writing limit (WL)
            if NH_10 >= 8:
                WL = 2
            elif NH_5 >= 3:
                WL = 5
            else:
                if T < 20:  # New writer
                    WL = 10
                else:
                    # Calculate WL_L based on hit rates
                    if HR_L < 0.1:
                        WL_L = 200 * max(HR_R, HR_L)
                    elif HR_L < 0.15:
                        WL_L = 20 + 1600 * (HR_L - 0.1)
                    elif HR_L < 0.2:
                        WL_L = 100 + 8000 * (HR_L - 0.15)
                    else:
                        WL_L = 500
                    
                    WL = max(5, math.floor(min(DN_30 * 5, WL_L)))
            
            print(f"[CN Smart Reflection] Daily Writing Limit (WL): {WL}")
            
        except Exception as wl_error:
            print(f"[CN Smart Reflection] Error calculating WL, using default 10: {wl_error}")
            WL = 10
        
        # Count notes written in last 24 hours (rolling window, production mode only)
        now = datetime.now()
        twenty_four_hours_ago = now - timedelta(hours=24)
        
        notes_last_24h = []
        for post_id, data in written_notes.items():
            if isinstance(data, dict) and data.get('note') is not None:
                # Skip test mode notes
                if data.get('test_mode', False):
                    continue
                # Skip "not_needed" notes (these don't count toward WL)
                if data.get('not_needed', False):
                    continue
                
                timestamp_str = data.get('timestamp', '')
                if timestamp_str:
                    try:
                        note_time = datetime.fromisoformat(timestamp_str)
                        if note_time >= twenty_four_hours_ago:
                            notes_last_24h.append({
                                'post_id': post_id,
                                'timestamp': note_time
                            })
                    except:
                        pass
        
        # Sort by timestamp (oldest first for age-out calculation)
        notes_last_24h.sort(key=lambda x: x['timestamp'])
        
        notes_written_24h = len(notes_last_24h)
        print(f"[CN Smart Reflection] Notes in last 24h: {notes_written_24h}/{WL}")
        
        # If we've already hit the daily limit, wait until oldest note ages out
        if notes_written_24h >= WL:
            if notes_last_24h:
                # Calculate when the oldest note will age out (24h from when it was written)
                oldest_note_time = notes_last_24h[0]['timestamp']
                age_out_time = oldest_note_time + timedelta(hours=24)
                time_until_age_out = (age_out_time - now).total_seconds() / 60.0  # in minutes
                
                # Add a small buffer (5 min) to ensure the note has fully aged out
                wait_time = max(time_until_age_out + 5, 5)
                
                print(f"[CN Smart Reflection] Limit reached! Oldest note ages out in {time_until_age_out:.0f} min (waiting {wait_time:.0f} min)")
                return wait_time
            else:
                # Shouldn't happen, but fallback to 60 min
                print(f"[CN Smart Reflection] Limit reached but no notes found, waiting 60 min")
                return 60
        
        # Under the limit: check again on a fixed cadence. The old pace estimate divided
        # the notes in the window by the time between the oldest and newest one, which
        # swung between "far behind" (10-min checks, each posting a reflection) and
        # "on pace" (7-hour waits) depending only on how the notes happened to cluster.
        wait_time = max(base_interval_minutes, CN_CHECK_INTERVAL_MINUTES)
        print(f"[CN Smart Reflection] Under the limit ({notes_written_24h}/{WL} notes in last 24h), next check in {wait_time:.0f} min")
        return wait_time
        
    except Exception as e:
        print(f"[CN Smart Reflection] Error calculating smart interval: {e}")
        import traceback
        print(traceback.format_exc())
        return max(base_interval_minutes, CN_CHECK_INTERVAL_MINUTES)

# The main loop
def main():
    # Initialize search term variables outside the restart loop so they persist across restarts
    auto_search_mode = False
    current_search_term = None
    used_search_terms = []  # Track all search terms used in this run
    
    # Check if auto search mode is enabled (only once at startup)
    if getattr(args, 'search_term', None):
        if args.search_term.lower() == 'auto':
            auto_search_mode = True
            print("[Main] Auto search mode enabled - will load or generate search terms")
            # Load persistent state if available
            loaded_current, loaded_used, loaded_ids = load_auto_search_state()
            if loaded_current:
                current_search_term = loaded_current
                used_search_terms = loaded_used
                print(f"[Main] Loaded persistent search term: '{current_search_term}' ({len(used_search_terms)} terms in history)")
            else:
                print("[Main] No persistent search terms found - will generate initial term")
        else:
            current_search_term = args.search_term
            used_search_terms.append(current_search_term)
            print(f"[Main] Using static search term: {current_search_term}")
    
    while True:
        try:
            # Authenticate with retry logic for network resilience
            retry_with_backoff(authenticate, max_retries=10, initial_delay=10)
        except Exception as e:
            print(f"[Main] Authentication failed after all retries: {e}")
            print(f"[Main] Waiting {RESTART_DELAY * 6} seconds before restart...")
            time.sleep(RESTART_DELAY * 6)  # Longer wait for network issues
            continue
        
        user_id = BOT_USER_ID
        
        # Fallback: If BOT_USER_ID is still None after authentication, use hardcoded value
        if user_id is None:
            user_id = 1948872778989666305  # @ConSenseAI's user ID
            print(f"[Main] Using fallback BOT_USER_ID: {user_id}")
        
        # Generate initial search term for auto mode (only if we don't have one yet)
        if auto_search_mode and not current_search_term:
            print("[Main] Generating initial search term for auto mode...")
            current_search_term = generate_auto_search_term(current_term=None, used_terms=used_search_terms)
            if current_search_term:
                used_search_terms.append(current_search_term)
                save_auto_search_state(current_search_term, used_search_terms)
                print(f"[Main] Generated initial search term: {current_search_term}")
            else:
                print("[Main] Warning: Failed to generate initial search term, will retry after first reflection")
        
        # Initialize the last summary counter after authentication so BOT_USER_ID is available
        try:
            baseline, total_replies, last_reflection = compute_baseline_replies_since_last_direct_post()
            # Start with the baseline (replies up to last reflection post). Subsequent triggers count replies after that post.
            last_summary_count = int(baseline)
            print(f"[Main] Initial last_summary_count (replies up to last reflection {last_reflection}): {last_summary_count} (total replies: {total_replies})")
        except Exception as e:
            print(f"[Main] Warning initializing last_summary_count from files: {e}")
            try:
                last_summary_count = get_total_bot_reply_count()
            except Exception:
                last_summary_count = 0
        # Initialize search safety stores
        try:
            if not os.path.exists(SENT_HASHES_FILE):
                with _atomic_open(SENT_HASHES_FILE) as f:
                    json.dump({}, f)
            if not os.path.exists(SEARCH_REPLY_COUNT_FILE):
                with _atomic_open(SEARCH_REPLY_COUNT_FILE) as f:
                    json.dump({}, f)
            if not os.path.exists(APPROVAL_QUEUE_FILE):
                with _atomic_open(APPROVAL_QUEUE_FILE) as f:
                    json.dump([], f)
            if not os.path.exists(FOLLOWED_USERS_LAST_CHECK_FILE):
                with _atomic_open(FOLLOWED_USERS_LAST_CHECK_FILE) as f:
                    json.dump({}, f)
            if not os.path.exists(FOLLOWED_USERS_REPLY_COUNT_FILE):
                with _atomic_open(FOLLOWED_USERS_REPLY_COUNT_FILE) as f:
                    json.dump({}, f)
            if not os.path.exists(FOLLOWED_USERS_ROTATION_FILE):
                with _atomic_open(FOLLOWED_USERS_ROTATION_FILE) as f:
                    json.dump({"last_index": 0, "last_checked": datetime.datetime.now().isoformat()}, f)
        except Exception as e:
            print(f"[SearchInit] Warning initializing search state files: {e}")
        
        # Initialize smart CN reflection tracking
        cn_smart_reflection = getattr(args, 'cn_smart_reflection', False)
        cn_on_reflection = getattr(args, 'cn_on_reflection', False)
        
        # Validate that cn_smart_reflection requires cn_on_reflection
        if cn_smart_reflection and not cn_on_reflection:
            print("[Main] WARNING: --cn_smart_reflection requires --cn_on_reflection True. Disabling smart reflection.")
            cn_smart_reflection = False
        
        if cn_smart_reflection:
            # Count from when the last run finished, so a restart (including the automatic
            # one after a dropped connection) doesn't push the next check back.
            last_cn_reflection_time = read_last_cn_check_time() or time.time()
            print(f"[Main] Smart CN reflection enabled - calculating initial interval based on current rate...")
            # Calculate smart interval on startup rather than defaulting to base delay
            cn_next_check_minutes = calculate_smart_cn_reflection_interval(
                username=username,
                base_interval_minutes=max(delay, 10)
            )
            since_last = (time.time() - last_cn_reflection_time) / 60.0
            print(f"[Main] Initial CN check interval: {cn_next_check_minutes:.0f} minutes, last run finished {since_last:.0f} min ago (will recalculate after each cycle)")
        
        try:
            while True:
                fetch_and_process_mentions(user_id, username)  # Changed from fetch_and_process_tweets

                # If a search term is available (either static or auto-generated), run the search pipeline
                # The search pipeline honors dry-run, human approval, dedupe and daily caps.
                if current_search_term:
                    try:
                        if auto_search_mode:
                            print(f"[Main] Running auto-generated search for term: {current_search_term}")
                        else:
                            print(f"[Main] Running search for term: {current_search_term}")
                        fetch_and_process_search(current_search_term, user_id=user_id)
                    except Exception as e:
                        print(f"[Main] Search error: {e}")
                        raise  # This will propagate the error to the outer loop and trigger a restart

                # Check tweets from followed users if enabled
                if getattr(args, 'check_followed_users', False):
                    try:
                        print(f"[Main] Checking tweets from followed users")
                        fetch_and_process_followed_users()
                    except Exception as e:
                        print(f"[Main] Followed users check error: {e}")
                        # Don't raise - just log and continue

                # Check for Community Notes eligible posts if enabled (unless running on reflection cycle)
                cn_on_reflection = getattr(args, 'cn_on_reflection', False)
                if getattr(args, 'check_community_notes', False) and not cn_on_reflection:
                    try:
                        print(f"[Main] Checking for Community Notes eligible posts")
                        cn_max_results = getattr(args, 'cn_max_results', 5)
                        cn_test_mode = getattr(args, 'cn_test_mode', True)
                        fetch_and_process_community_notes(user_id=user_id, max_results=cn_max_results, test_mode=cn_test_mode, post_client=post_client)
                    except Exception as e:
                        print(f"[Main] Community Notes check error: {e}")
                        # Don't raise - just log and continue

                # Smart CN Reflection: Time-based CN checks to hit daily writing limit
                # This runs independently of the regular reflection cycle
                if cn_smart_reflection and getattr(args, 'check_community_notes', False):
                    try:
                        current_time = time.time()
                        time_since_last_cn_check = (current_time - last_cn_reflection_time) / 60.0  # in minutes
                        
                        if time_since_last_cn_check >= cn_next_check_minutes:
                            print(f"\n{'='*80}")
                            print(f"[CN Smart Reflection] Time-based CN check triggered ({time_since_last_cn_check:.1f} min since last check)")
                            print(f"{'='*80}\n")
                            
                            # Run Community Notes check
                            try:
                                cn_max_results = getattr(args, 'cn_max_results', 5)
                                cn_test_mode = getattr(args, 'cn_test_mode', True)
                                notes_written = fetch_and_process_community_notes(
                                    user_id=user_id, 
                                    max_results=cn_max_results, 
                                    test_mode=cn_test_mode, 
                                    post_client=post_client
                                )
                                
                                # Post reflection on recent threads (includes CN notes)
                                print(f"[CN Smart Reflection] Posting reflection on recent bot threads (including CN)")
                                try:
                                    reflection_count = int(args.post_interval)  # Use same count as regular reflections
                                    created_id = post_reflection_on_recent_bot_threads(reflection_count)
                                    if created_id:
                                        print(f"[CN Smart Reflection] Reflection posted successfully: {created_id}")
                                    else:
                                        print(f"[CN Smart Reflection] Reflection post was skipped or failed")
                                except Exception as reflection_error:
                                    print(f"[CN Smart Reflection] Error posting reflection: {reflection_error}")
                                    # Don't fail the whole cycle if reflection fails
                                
                                # Count the next wait from when this run finished, not when it
                                # started: a run takes 15-30 min, which used to eat the whole wait.
                                last_cn_reflection_time = time.time()
                                
                                # Calculate next check interval based on smart algorithm
                                cn_next_check_minutes = calculate_smart_cn_reflection_interval(
                                    username=username, 
                                    base_interval_minutes=max(delay, 10)
                                )
                                
                                print(f"\n[CN Smart Reflection] Next CN check in {cn_next_check_minutes:.0f} minutes")
                                
                            except Exception as cn_error:
                                print(f"[CN Smart Reflection] Error during CN check: {cn_error}")
                                # Don't raise - just log and continue
                                # Keep the same interval for retry
                        else:
                            remaining_minutes = cn_next_check_minutes - time_since_last_cn_check
                            if remaining_minutes > 0:
                                print(f"[CN Smart Reflection] Next CN check in {remaining_minutes:.0f} min (every {cn_next_check_minutes:.0f} min)")
                    
                    except Exception as smart_cn_error:
                        print(f"[CN Smart Reflection] Error in smart reflection logic: {smart_cn_error}")
                        import traceback
                        print(traceback.format_exc())

                # Check whether enough bot replies have occurred to trigger a reflection post
                try:
                    current_count = get_total_bot_reply_count()
                    print(f"[Main] Current successful post count: {current_count} (last: {last_summary_count})")
                    if (current_count - last_summary_count) >= int(args.post_interval):
                        print(f"[Main] Triggering reflection: {args.post_interval} posts reached")
                        created_id = post_reflection_on_recent_bot_threads(int(args.post_interval))
                        # Only advance the baseline if a reflection was actually posted
                        if created_id:
                            last_summary_count = current_count
                            
                            # Run Community Notes check on reflection cycle if enabled
                            # Skip if smart CN reflection is enabled (it handles CN checks on its own schedule)
                            if getattr(args, 'check_community_notes', False) and cn_on_reflection and not cn_smart_reflection:
                                try:
                                    print(f"[Reflection] Checking for Community Notes eligible posts")
                                    cn_max_results = getattr(args, 'cn_max_results', 5)
                                    cn_test_mode = getattr(args, 'cn_test_mode', True)
                                    fetch_and_process_community_notes(user_id=user_id, max_results=cn_max_results, test_mode=cn_test_mode, post_client=post_client)
                                except Exception as e:
                                    print(f"[Reflection] Community Notes check error: {e}")
                                    # Don't raise - just log and continue
                            
                            # If in auto search mode, generate a new search term
                            if auto_search_mode:
                                print(f"[Main] Auto search mode: generating new search term (used terms: {used_search_terms})")
                                new_term = generate_auto_search_term(current_term=current_search_term, used_terms=used_search_terms)
                                if new_term:
                                    current_search_term = new_term
                                    used_search_terms.append(new_term)
                                    save_auto_search_state(current_search_term, used_search_terms)
                                    print(f"[Main] Updated search term to: {current_search_term}")
                                    print(f"[Main] All used search terms this run: {used_search_terms}")
                                else:
                                    print("[Main] Warning: Failed to generate new search term, keeping current term")
                except Exception as e:
                    print(f"[Main] Error checking/triggering reflection: {e}")

                print(f'Waiting for {delay*backoff_multiplier} min before fetching more mentions')
                time.sleep(delay*60*backoff_multiplier)  # Wait before the next check
        except (socket.gaierror, ConnectionError, OSError) as e:
            # Network-related errors - use longer backoff
            print(f"Network error detected: {e}")
            print(f"This may be due to internet outage or DNS failure")
            print(f"Restarting script in {RESTART_DELAY * 6} seconds (60 sec) to allow network recovery...")
            time.sleep(RESTART_DELAY * 6)
            continue
        except (tweepy.TweepyException, Exception) as e:
            print(f"Critical error triggering restart: {e}")
            print(f"Restarting script in {RESTART_DELAY} seconds...")
            time.sleep(RESTART_DELAY)
            continue
        except KeyboardInterrupt:
            print("\nStopping AutoGrok.")
            break

if __name__ == "__main__":
    main()

