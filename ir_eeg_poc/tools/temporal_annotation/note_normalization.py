"""Conservative Vietnamese observation-note interpretation with verbatim evidence."""
import re
import unicodedata


VERSION = 'vietnamese_observation_rules_1.1'
EVENT_PATTERNS = {
    'eye_closed': r'nham\s+mat|khep\s+mat|mat\s+(?:(?:trai|phai)\s+)?(?:khep|nham|lim)|mi\s+(?:nang|sup)',
    'blink_cluster': r'chop(?:\s+mat)?|mat\s+chop|nhay\s+mat',
    'yawn': r'ngap',
    'head_nod': r'gat(?:\s+(?:ru|dau))?|ru(?:\s+dau)?',
    'head_motion': r'ngang\s+dau|ngua\s+dau|ha\s+(?:cam|dau)|quay\s+dau|nghieng\s+dau',
    'eye_open': r'mat\s+(?:(?:trai|phai)\s+)?mo|mo\s+mat',
    'drowsiness_impression': r'buon\s+ngu|lo\s+do|ngu\s+gat',
    'alertness_impression': r'tinh\s+tao',
    'visibility': r'giat|lag|mo\s+hinh|thieu\s+anh|goc\s+quay|che\s+mat',
}
NEGATIVE = re.compile(r'\b(?:khong|ko|k|chua)\b')
UNCERTAIN = re.compile(r'hinh\s+nhu|co\s+le|chua\s+chac|khong\s+chac|chua\s+ro|khong\s+ro|giong|nho\s+dau|thu\s+doi\s+chieu')


def fold(text):
    return ''.join(character for character in unicodedata.normalize('NFD', text.lower().replace('đ', 'd'))
                   if not unicodedata.combining(character))


def clauses(text):
    """Keep commas within a clause so 'không gật, rũ đầu' retains its negation."""
    parts = re.split(r'[;.!?\n]+|\b(?:nhưng(?: mà)?|nhung|chứ|chu)\b', text, flags=re.I)
    return [part.strip() for part in parts if part.strip()]


def mention_polarity(fragment, position):
    prefix = fragment[:position]
    negative = list(NEGATIVE.finditer(prefix))
    if negative:
        last_negative = negative[-1]
        tail = prefix[last_negative.start():]
        # 'không gật, có nhắm mắt' explicitly starts another affirmative statement.
        independent_affirmation = re.search(r',\s*(?:co|van|nhieu)\b', tail)
        if not independent_affirmation:
            if re.search(r'\bqua\s*$', tail):
                return 'uncertain'
            if re.search(r'chua\s+chac|khong\s+chac|chua\s+ro|khong\s+ro|chua\s+phai|nho\s+dau', prefix):
                return 'uncertain'
            return 'denied'
    if UNCERTAIN.search(fragment):
        return 'uncertain'
    return 'affirmed'


def time_mentions(text, duration):
    result = []
    pattern = r'(?:(?:tu|khoang|tam|giay)\s+)?(\d+(?:[.,]\d+)?)\s*(?:s\b|giay\b)'
    for match in re.finditer(pattern, fold(text)):
        seconds = float(match.group(1).replace(',', '.'))
        if 0 <= seconds <= duration:
            result.append(dict(seconds=seconds, approximate=bool(re.search(r'khoang|tam|loanh', fold(text))),
                               source='user_explicit_time_mention', inferred_event_boundary=False))
    # This common form omits the unit after a word explicitly denoting time.
    for match in re.finditer(r'(?:tu\s+khoang|tu\s+moc|sau\s+moc|giay|doan|khoang)\s+(\d+(?:[.,]\d+)?)\b', fold(text)):
        if re.match(r'\s*(?:lan|cai|nguoi)\b', fold(text)[match.end():]):
            continue
        seconds = float(match.group(1).replace(',', '.'))
        if seconds <= duration and not any(row['seconds'] == seconds for row in result):
            result.append(dict(seconds=seconds, approximate=True, source='user_explicit_time_mention',
                               inferred_event_boundary=False))
    return result


def normalize(note, scope, candidate_type=None, source_id=None):
    assertions = []
    for raw_clause in clauses(note):
        fragment = fold(raw_clause)
        found = False
        for event_type, pattern in EVENT_PATTERNS.items():
            matches = list(re.finditer(r'\b(?:' + pattern + r')\b', fragment))
            if not matches:
                continue
            found = True
            polarities = {mention_polarity(fragment, match.start()) for match in matches}
            polarity = next(iter(polarities)) if len(polarities) == 1 else 'uncertain'
            if event_type == 'head_nod' and 'ngu gat' in fragment and not re.search(r'gat\s+dau|ru\s+dau|gat\s+ru', fragment):
                continue
            assertions.append(dict(event_type=event_type, polarity=polarity, source_clause=raw_clause,
                                   scope_start=scope['start'], scope_end=scope['end'],
                                   event_start_seconds=None, event_end_seconds=None,
                                   interpretation_status='machine_proposal'))
        if not found and candidate_type and re.search(r'dung\s+nhu+\s+goi\s+y', fragment):
            assertions.append(dict(event_type=candidate_type, polarity='affirmed', source_clause=raw_clause,
                                   scope_start=scope['start'], scope_end=scope['end'],
                                   event_start_seconds=None, event_end_seconds=None,
                                   interpretation_status='machine_proposal', inherited_type_from_scope=True))
    side_mentions = []
    if 'mat trai' in fold(note):
        side_mentions.append('left')
    if 'mat phai' in fold(note):
        side_mentions.append('right')
    mentions = time_mentions(note, scope.get('duration', 600))
    for mention in mentions:
        mention['outside_selected_scope'] = not scope['start'] <= mention['seconds'] < scope['end']
    return dict(version=VERSION, source_record_id=source_id, original_note=note,
                session_id=scope['session_id'], scope_start=scope['start'], scope_end=scope['end'],
                assertions=assertions, user_time_mentions=mentions,
                side_mentions=side_mentions, confirmed_eye_side=None,
                interpretation_status='machine_proposal',
                needs_interpretation_review=not assertions or any(row['polarity']=='uncertain' for row in assertions)
                or any(row['outside_selected_scope'] for row in mentions),
                observer_O_inferred=False, self_reported_KSS_inferred=False,
                event_boundaries_confirmed=False)
