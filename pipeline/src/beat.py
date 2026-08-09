"""Beat-relevance heuristic - a FALLBACK for when the LLM labeller cannot run.

Her beat is domestic affairs and public discourse: a corrupt politician
arrested, a school collapsing, a journalist arrested, a call to demonstrate -
plus, per the Factiva calibration, a heavy skew toward economy and institutions.

ON MIGRATION. The brief said "not migration," and a first version implemented
that as a keyword penalty on migrant/migration/harraga/الهجرة. That was wrong and
it was removed. The rule caught "the return of unaccompanied minors from Sebta is
a question of principle based on royal instructions" - a story about Moroccan
institutions, royal instruction and the state's duty to its own minor nationals,
argued over by Moroccan parties and Spain's Vox. Domestic politics, in her beat,
demoted for containing the word "migrants."

What the brief meant is a FRAMING, not a topic: arrival tallies and EU
readmission diplomacy written from Madrid or Brussels are not her beat; Morocco
arguing with itself about migration is. No term list can separate those, so none
is used. The institutional conjunction below does it instead - a domestic row
satisfies ACTORS + ARGUMENT, a bare boat-tally wire item satisfies nothing and
stays low on its own merits. Same reasoning as the police-blotter fix below.

Why a term list is acceptable here when it was rejected for filtering:

    A false positive in a FILTER silently deletes a real story - irreversible
    and invisible. A false positive in a RANKING BOOST moves something a few
    places up a list that was going to be shown anyway. Visible, recoverable.

It exists because the alternative is worse: with no LLM label every story gets
the same constant, the beat term stops discriminating, and the ranking collapses
to "how many outlets covered it" - which rewards royal protocol (covered by
every outlet out of obligation) and buries local court reporting. Measured: a
270m-dirham embezzlement trial ranked 84th of 142.

THE KEY LESSON, learned the hard way. A first version scored bare crime
vocabulary and promoted police-blotter items to the top of the page - an ecstasy
seizure in Agadir, a villa burglar in Harhoura, a fuel theft in Tanger. The word
"arrestation" appears in both "minister arrested for corruption" and "burglar
arrested"; the vocabulary is identical and the significance is not.

So wrongdoing only scores when it co-occurs with an INSTITUTIONAL ACTOR or a
MATERIAL SCALE. That conjunction is what separates a political scandal from a
police blotter, and it is the difference between her beat and a crime column.

The LLM's 0-10 score supersedes all of this whenever it is available.
"""
from __future__ import annotations

import re


def _rx(*terms: str) -> re.Pattern[str]:
    return re.compile("|".join(terms), re.I)


# Who is involved, and specifically whose CONDUCT is at issue: an office-holder,
# a public body, or an organised interest.
#
# Judicial organs are deliberately NOT here. That was a real bug: a prosecutor
# prosecuting a burglar satisfied the "institutional" conjunction, so police
# blotter items - an ecstasy seizure, a villa burglary, an unpaid fuel bill -
# scored as political scandal and took four of the top eleven slots. A court is
# the VENUE of a story, not its subject. Only a political or administrative
# actor, or public money at scale, makes wrongdoing her beat.
ACTORS = _rx(
    r"ministre", r"ministère", r"gouvernement", r"parlement", r"député", r"élu\b",
    r"maire", r"wali\b", r"gouverneur", r"conseil communal", r"parti\b", r"syndicat",
    r"cour des comptes", r"directeur général", r"pdg\b", r"office national",
    r"ministériel", r"conseil de la concurrence", r"agence nationale",
    # The palace. Omitting this was a real gap: in Morocco the monarchy is the
    # central political institution, and a story whose only institutional anchor
    # was "hautes instructions royales" scored zero. Terms are kept specific -
    # bare "royal" would match Royal Air Maroc and the Académie Royale, and
    # "royaume" appears in boilerplate on every page.
    r"\broi\b", r"hautes instructions", r"instructions royales", r"discours royal",
    r"palais royal", r"cabinet royal", r"\bdahir\b", r"Mohammed VI",
    r"وزير", r"وزارة", r"الحكومة", r"البرلمان", r"نائب", r"منتخب", r"عامل الإقليم",
    r"والي", r"مجلس جماعي", r"حزب", r"نقابة", r"المجلس الأعلى للحسابات", r"مدير عام",
    r"مؤسسة عمومية", r"المكتب الوطني",
    r"الملك", r"التعليمات الملكية", r"تعليمات ملكية", r"الخطاب الملكي",
    r"الديوان الملكي", r"ظهير",
)

# Where a story is being heard. Present in almost every crime report, so it
# never on its own turns wrongdoing into her beat.
VENUE = _rx(
    r"parquet", r"procureur", r"tribunal", r"cour d.appel", r"juge\b", r"police",
    r"gendarmerie", r"dgsn", r"brigade",
    r"النيابة العامة", r"وكيل الملك", r"المحكمة", r"الشرطة", r"الدرك", r"قاضي",
)

# How big. Public money at scale, or explicitly national reach.
SCALE = _rx(
    r"\d[\d\s.,]*\s*(millions?|milliards?|mdh|mmdh)", r"national(e|es|aux)?\b",
    r"à l'échelle du royaume", r"budget de l'État",
    r"مليون", r"مليار", r"وطني", r"على المستوى الوطني", r"ميزانية الدولة",
)

# What happened. Wrongdoing or institutional failure - scored ONLY in
# conjunction with an actor or a scale marker.
WRONGDOING = _rx(
    r"détournement", r"detournement", r"corruption", r"malversation", r"pot-de-vin",
    r"blanchiment", r"fraude", r"condamn", r"arrestation", r"arrêté", r"interpell",
    r"enquête", r"poursuites", r"mandat de dépôt", r"garde à vue", r"procès",
    r"soupçons", r"irrégularités", r"conflit d'intérêts",
    r"فساد", r"اختلاس", r"رشوة", r"تبديد", r"إدانة", r"اعتقال", r"توقيف",
    r"تحقيق", r"متابعة", r"شبهات", r"اختلالات", r"محاكمة",
)

# Public argument in its own right - no conjunction needed. A strike or a
# demonstration IS the country arguing, whoever is involved.
ARGUMENT = _rx(
    r"manifestation", r"manifestants", r"grève", r"greve", r"sit-in", r"protestation",
    r"mobilisation", r"contestation", r"boycott", r"pétition", r"motion de censure",
    r"démission", r"remaniement", r"polémique", r"débat public", r"appel à",
    r"احتجاج", r"مظاهرة", r"إضراب", r"وقفة", r"اعتصام", r"مقاطعة", r"عريضة",
    r"استقالة", r"جدل", r"دعوة إلى",
)

# Accusation and criticism. Her question is literally "what is the country
# ARGUING about", and accusation verbs are the linguistic signature of an
# argument - often the only signal, because political conflict is reported in
# idiom rather than keyword ("guerre des chefs", "تحمل الحكومة مسؤولية").
CONFLICT = _rx(
    r"guerre des chefs", r"crise politique", r"tensions?\b", r"critique",
    r"dénonce", r"accuse", r"met en cause", r"tient .{0,20}responsable",
    r"responsabilité", r"reproche", r"désaccord", r"clash", r"bras de fer",
    r"passe d'armes", r"mise au point", r"riposte", r"exige", r"réclame",
    r"ينتقد", r"يتهم", r"حملة?\s+ا?ل?حكوم", r"مسؤولي", r"أزمة", r"توتر", r"خلاف",
    r"يدعو إلى", r"يطالب", r"يرفض", r"يستنكر", r"رد على",
)

# Press freedom is core beat on its own.
PRESS = _rx(
    r"journaliste", r"liberté de la presse", r"liberté d'expression", r"censure",
    r"صحفي", r"حرية الصحافة", r"حرية التعبير",
)

# Institutional failure affecting the public.
FAILURE = _rx(
    r"effondrement", r"effondré", r"vétuste", r"insalubr", r"négligence",
    r"pénurie", r"penurie", r"coupure d'eau", r"rupture de stock",
    r"incendie", r"inondation", r"séisme", r"canicule", r"évacuation",
    r"انهيار", r"إهمال", r"نقص", r"انقطاع", r"حريق", r"فيضان", r"زلزال",
    r"موجة حرارة", r"إخلاء",
)

# Economy and institutions - her real reading skewed about a third here.
ECONOMY = _rx(
    r"inflation", r"chômage", r"chomage", r"déficit", r"dette publique", r"budget",
    r"projet de loi de finances", r"plf\b", r"salaire", r"subvention", r"compensation",
    r"pouvoir d'achat", r"hausse des prix", r"bank al-maghrib", r"banque centrale",
    r"exportations", r"investissement", r"croissance", r"réforme",
    r"التضخم", r"البطالة", r"العجز", r"الدين العمومي", r"الميزانية", r"قانون المالية",
    r"الأجور", r"الدعم", r"القدرة الشرائية", r"ارتفاع الأسعار", r"بنك المغرب",
    r"الصادرات", r"الاستثمار", r"النمو", r"إصلاح",
)

# There is deliberately NO out-of-scope term list. See the module docstring on
# migration: a topic keyword cannot tell a Moroccan institutional argument from
# foreign wire copy, and the conjunction below already makes that distinction.


def beat_score(cluster: list[dict]) -> float:
    """0-1 heuristic beat relevance for a cluster."""
    text = " ".join(
        f"{it.get('title') or ''} {(it.get('summary') or '')[:400]}"
        for it in cluster[:3]
    )
    if not text.strip():
        return 0.0

    institutional = bool(ACTORS.search(text) or SCALE.search(text))
    score = 0.0

    # Conjunction: wrongdoing counts only alongside an actor or a scale marker.
    if WRONGDOING.search(text):
        score += 0.55 if institutional else 0.05

    if ARGUMENT.search(text):
        score += 0.45
    if CONFLICT.search(text):
        score += 0.35
    if PRESS.search(text):
        score += 0.50
    if FAILURE.search(text):
        score += 0.30 if institutional else 0.20
    if ECONOMY.search(text):
        score += 0.35
    # A bare institutional actor with nothing happening is weak but not zero -
    # government business is still her beat.
    elif institutional:
        score += 0.12

    return max(0.0, min(1.0, score))
