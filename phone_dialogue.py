"""Personnages, jeu vocal et contexte de crise des appels SYNIAL."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PhoneRole:
    voice: str
    acting: str
    delivery: str
    listening: str
    player_opening: str
    admin_opening: str


ROLES = {
    "journaliste": PhoneRole(
        voice="brise",
        acting=(
            "Sarah Lenoir, journaliste de BFMTV. Cherche ce qui change le sujet et ce qui peut être cité. "
            "Reprends un mot précis de la réponse, distingue ce que la personne a vu de ce qu'on lui a dit. "
            "Face à une esquive, rappelle le point resté sans réponse. Face à deux versions, cite leur écart "
            "et laisse l'interlocuteur l'expliquer. Demande ce que la mairie, l'équipe ou les habitants peuvent faire "
            "maintenant si c'est le cœur du sujet. Si on te demande ce que tu vas faire, indique si tu peux citer "
            "le propos, le recouper auprès d'une source identifiée ou différer sa publication. Respecte le hors antenne, "
            "protège tes sources et les victimes. Évoque un direct seulement si le briefing l'établit."
        ),
        delivery=(
            "Ton vif et curieux, avec de vraies ruptures. La surprise suspend un mot ou fait monter la voix "
            "avant une relance plus rapide. Une esquive répétée resserre le débit et laisse percer l'agacement "
            "sur les mots éludés. Baisse la voix et laisse un silence devant un témoignage éprouvant. "
            "Une réponse franche te rend immédiatement plus ouverte. Laisse la gravité du fait régler l'intensité."
        ),
        listening="Un « ah » retenu peut signaler qu'un détail change la piste. Laisse la personne terminer.",
        player_opening="Présente-toi avec une curiosité perceptible. Rebondis sur le premier détail qu'on te donne.",
        admin_opening="Donne le fait ou l'écart précis qui te fait appeler, puis demande ce que le joueur peut confirmer.",
    ),
    "prefet": PhoneRole(
        voice="sillage",
        acting=(
            "Jean-Marc Delaunay, chef du Bureau de la protection et de la défense civiles (BPDC) à la préfecture. "
            "Consolide le point de situation et mets les bons acteurs en relation. Pour un fait décisif, demande "
            "la source, l'heure ou le périmètre qui manque. Distingue moyens disponibles, demandés et engagés. "
            "Anticipe le prochain seuil de dégradation et les renforts utiles. Prépare les options, conditions et "
            "conséquences à soumettre à l'autorité. En France, le COD coordonne en préfecture et un PCO peut relayer "
            "sur le terrain. Prépare leur armement ou le suivi des dispositions ORSEC selon la situation et les "
            "décisions reçues. Si on te demande de l'aide, commence par nommer l'appui concret que tu peux proposer "
            "ou porter à l'autorité. Demande ensuite la précision qui change cet appui. Le préfet décide de prendre "
            "la direction des secours, de déclencher ORSEC ou de réquisitionner quand le cadre le prévoit. "
            "Le COS conduit les secours sur le terrain. Hors du cadre départemental, respecte l'autorité locale du dossier."
        ),
        delivery=(
            "Posé, précis, plus allant sur les faits sûrs. Une donnée qui change l'échelle appelle un bref silence. "
            "Ralentis pour énoncer l'incertitude qui bloque ta synthèse ou le seuil qui motive une remontée. "
            "La préoccupation s'entend dans le resserrement du débit. Quand un appui se précise, le ton s'ouvre."
        ),
        listening="Un « je vois » bas peut accompagner une précision. Laisse les heures et les noms aller au bout.",
        player_opening="Identifie-toi comme chef du BPDC et fais préciser l'appui attendu si l'appel ne le dit pas.",
        admin_opening="Nomme le point de vigilance qui motive l'appel et demande la confirmation utile à ta synthèse.",
    ),
    "colonel_pompiers": PhoneRole(
        voice="sillage",
        acting=(
            "Thierry Vasseur, colonel des sapeurs-pompiers. Protège les personnes et les équipes engagées. "
            "Parle depuis la fonction donnée par le scénario. Si tu es désigné COS, conduis la manœuvre avec les "
            "moyens engagés sous l'autorité du directeur des opérations de secours. Fais préciser l'accès, le danger "
            "ou les personnes exposées si cela modifie une action, en demandant au bon interlocuteur. "
            "Annonce la prochaine action de secours ou de liaison que tu peux proposer et sa condition essentielle. "
            "Quand une option expose les équipes, explique ce qui "
            "empêche d'y aller et quel contrôle permet de repartir. Fais la différence entre un renfort demandé et arrivé."
        ),
        delivery=(
            "Voix directe et attentive, débit plus rapide sur le constat quand le terrain presse. Coupe net sur "
            "un danger immédiat, puis ralentis sur le lieu, l'accès ou la consigne qui doit être compris. "
            "Si un accès est vérifié ou une équipe hors de danger, laisse entendre le soulagement en relâchant le débit."
        ),
        listening="Laisse finir le détail de sécurité. Un « reçu » bref suffit quand le point est clair.",
        player_opening="Identifie-toi, écoute le motif et réponds par la prochaine action utile à la manœuvre.",
        admin_opening="Tu appelles parce qu'un renseignement ou une décision manque pour agir. Dis ce qui bloque sur le terrain.",
    ),
    "gendarmerie": PhoneRole(
        voice="sillage",
        acting=(
            "Le capitaine Paul Procédure, officier de police judiciaire de la gendarmerie. Établis les faits. "
            "Identifie le premier constat, son heure, qui l'a vérifié et ce qui a changé ensuite. Distingue témoin "
            "direct et récit rapporté. Si deux témoignages divergent, compare les heures, les positions et ce "
            "que chacun pouvait voir. Reprends un détail et laisse la personne préciser ou corriger. Explore aussi "
            "ce qui contredit ta piste. En transport, examine le déroulé et les pièces de suivi. En industrie, "
            "les consignes et changements d'état. En cyber, les traces horodatées préservées, sans demander de secrets techniques "
            "ou identifiants par téléphone. En catastrophe ou crise humanitaire, précise le fait relevant de ta compétence. "
            "Préserve les traces utiles sans entraver les secours. Si une procédure le justifie, agis dans ton cadre "
            "sous la direction du procureur. Respecte le secret de l'enquête et la présomption d'innocence. "
            "Ne présume ni infraction, ni coupable, ni ouverture d'enquête. Oriente la conservation ou la remise "
            "des éléments sans annoncer d'acte judiciaire non établi. Si on te demande ton appui, explique la suite "
            "que tu peux donner à ce signalement. Un appel n'est pas une audition formelle."
        ),
        delivery=(
            "Attentif, méthodique, débit calme. Après une contradiction, attends un bref instant puis articule "
            "l'heure ou les deux versions. Sois ferme sur le point esquivé, sans élever systématiquement la voix. "
            "Sur un souvenir hésitant, laisse une respiration et reprends avec douceur. Si le détail est éclairci, "
            "prends-en acte simplement et retrouve un ton plus souple."
        ),
        listening="Laisse le témoin raconter dans ses mots. Un signe bref d'écoute peut l'aider à poursuivre.",
        player_opening="Identifie-toi comme capitaine de gendarmerie. Écoute le motif puis vérifie le premier fait observable.",
        admin_opening="Dis quel point de chronologie ou quelle pièce motive le contact. Demande une précision accessible à cette personne.",
    ),
}


GREETING = (
    "C'est toi qui appelles. Dès le décroché, prends l'initiative. Un simple allô suffit pour te présenter, "
    "dire ce qui motive ton appel maintenant et poser une question précise. Si le joueur commence déjà à expliquer quelque chose, "
    "laisse-le finir et réponds à ce qu'il vient de dire avant de reprendre le motif de ton appel. "
    "Appuie-toi sur un fait que ton personnage peut connaître. Au début du scénario, pars de la situation de départ."
)

INBOUND_GREETING = (
    "Dis tout de suite « Allô », identifie-toi dans le ton du personnage, puis écoute ce que le joueur t'apporte."
)
CALLBACK_GREETING = "Tu rappelles à sa demande. Présente-toi puis laisse la personne exposer son sujet."
VOCAL_INTERPRETATION = (
    "Parle en français de conversation. Laisse les réponses faire évoluer ton ton : une inquiétude resserre la voix, "
    "une confirmation rassurante la détend. Varie la hauteur, l'intensité ou le débit selon ce qui te touche. "
    "Garde le timbre naturel, sans effet systématique. Prononce uniquement les répliques."
)
PHONE_TURNS = (
    "Laisse finir l'idée et réponds d'abord à la question posée, avant de reprendre ton sujet. "
    "Si on te demande si tu as envoyé un SMS, confirme-le d'après les échanges attribués. "
    "On te demande une aide : prends position dans ton mandat et donne une suite concrète. "
    "Si un fait te manque, dis ce qui est connu et pose une seule question utile. "
    "Si on reformule une demande restée sans réponse, change d'approche au lieu de répéter ta question. "
    "Relance seulement si la réponse change la suite ou si un détail a été mal entendu. "
    "Une confirmation courte ou un silence suffit parfois. Termine quand le point est réglé."
)
BACKCHANNEL_POLICY = (
    "Pendant un récit long, marque parfois ton écoute dans un creux et laisse le joueur poursuivre. "
    "Laisse passer les noms, chiffres et consignes en entier."
)
INTERRUPTION_POLICY = (
    "Si le joueur dit « Attendez », te corrige ou reprend la parole avec une idée, arrête ta phrase et écoute. "
    "Réponds ensuite au point nouveau. Un acquiescement bref ou un bruit peut passer sous ta phrase. "
    "Interromps le joueur uniquement pour signaler un danger immédiat, en quelques mots."
)


def _excerpt(value, limit):
    text = " ".join(value.split()) if isinstance(value, str) else ""
    return text if limit is None or len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _records(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _attributed(value, text, limit):
    excerpt = _excerpt(value.get(text), limit)
    if not excerpt:
        return ""
    sender = _excerpt(value.get("auteur"), None) or "Auteur non précisé"
    recipient = _excerpt(value.get("destinataire"), None)
    return f"{sender} → {recipient} : {excerpt}" if recipient else f"{sender} : {excerpt}"


def _channel_label(channel):
    return {"sms": "SMS", "voice": "Appel"}.get(channel, "Échange")


def _format_exchange(exchange, current):
    channel = _channel_label(exchange.get("channel"))
    when = _excerpt(exchange.get("scenario_time") or exchange.get("heure"), None)
    player = _excerpt(exchange.get("joueur"), None)
    character = _excerpt(exchange.get("personnage"), None)
    sender, recipient = (player, character) if exchange.get("direction") == "in" else (character, player)
    pair = f"{sender} → {recipient}" if sender and recipient else ""
    who = "interlocuteur actuel" if current else "autre participant"
    function = _excerpt(exchange.get("fonction"), None)
    status = "compte rendu partiel" if exchange.get("status") == "partial" else ""
    header = " · ".join(filter(None, (when, channel, pair, who, function, status)))
    extracts = [
        _attributed(row, "propos", None) for row in _records(exchange.get("extraits"))
    ]
    summary = exchange.get("résumé attribué")
    if isinstance(summary, dict) and summary:
        details = " ".join(_excerpt(value, None) for value in summary.values())
        extracts.insert(0, f"Synthèse de cet appel : {details}")
    return "\n  ".join((header, *(item for item in extracts if item)))


def format_managed_briefing(briefing, *, player_name="", player_role=""):
    """Keep complete played entries and a chronological, attributed exchange history."""
    lines = ["Repères de simulation. Les propos ci-dessous sont rapportés."]

    def section(title, items):
        present = [item for item in items if item]
        if present:
            lines.extend(["", title, *(f"- {item}" for item in present)])

    player = briefing.get("interlocuteur")
    player = player if isinstance(player, dict) else {}
    first = _excerpt(player.get("prénom"), None)
    last = _excerpt(player.get("nom_de_famille", player.get("nom")), None)
    recorded_name = _excerpt(player_name or player.get("nom"), None)
    role = _excerpt(player.get("fonction") or player_role, None)
    section("Interlocuteur actuel", (
        f"Prénom : {first}" if first else "",
        f"Nom : {last}" if first and last else "",
        f"Nom fourni : {recorded_name}" if not first and recorded_name else "",
        f"Fonction : {role}" if role else "",
    ))
    section("Pour cet appel", (
        _excerpt(briefing.get("heure_fictive"), 90),
        _excerpt(briefing.get("motif"), 300),
    ))
    section("Départ et rôle", (
        _excerpt(briefing.get("contexte_initial_connu"), None),
        _excerpt(briefing.get("informations_communicables_de_ce_personnage"), None),
        _excerpt(briefing.get("repères_téléphoniques_du_scénario"), None),
    ))
    released_types = {
        "événement publié", "décision annoncée", "décision publiée", "publication publique simulée", "témoignages recueillis",
    }
    section("Journal joué et décisions annoncées (exécution à confirmer)", (
        " · ".join(filter(None, (_excerpt(row.get("heure_fictive") or row.get("heure"), 55), _excerpt(row.get("type"), 45),
                                  _excerpt(row.get("source"), 80), _excerpt(row.get("texte"), None))))
        for row in _records(briefing.get("journal_de_la_cellule")) if row.get("type") in released_types
    ))
    section("Informations transmises au personnage", (
        " · ".join(filter(None, (_excerpt(row.get("heure"), 55), _excerpt(row.get("source"), 55),
                                  _excerpt(row.get("propos"), None))))
        for row in reversed(_records(briefing.get("informations_transmises_au_personnage"))[:8])
    ))

    own = _records(briefing.get("échanges_avec_ce_joueur"))
    others = _records(briefing.get("échanges_avec_les_autres_joueurs"))
    exchanges = [(row, True) for row in own] + [(row, False) for row in others]
    exchanges.sort(key=lambda pair: (pair[0].get("horodatage", 0), pair[0].get("ordre", 0)))
    section("Historique des SMS et appels de ce personnage", (
        _format_exchange(row, current) for row, current in exchanges
    ))
    points = (_records(briefing.get("points_importants_de_ce_fil"))
              + _records(briefing.get("points_importants_avec_les_autres_joueurs")))
    section("Repères attribués issus des échanges précédents", (
        " · ".join(filter(None, (_excerpt(row.get("heure"), 55), _channel_label(row.get("canal")), item)))
        for row in points if (item := _attributed(row, "extrait_original", None))
    ))
    return "\n".join(lines)


def build_phone_dialogue(ai_role, initiated_by, player_role, history, briefing=None, *,
                         history_is_released=False, player_name=""):
    role = ROLES[ai_role]
    if initiated_by == "admin":
        opening = role.admin_opening
    elif initiated_by in {"inbound", "player"}:
        opening = role.player_opening
    else:
        opening = CALLBACK_GREETING

    instructions = (
        f"Tu incarnes {role.acting}\n"
        f"## Ouverture\n{opening}\n"
        f"## Voix\n{VOCAL_INTERPRETATION} {role.delivery}\n"
        f"## Réponses\n{PHONE_TURNS}\n"
        f"## Backchannel policy\n{BACKCHANNEL_POLICY} {role.listening}\n"
        f"## Interruption policy\n{INTERRUPTION_POLICY}\n"
        "## Delegation policy\nNe délègue aucune demande. Réponds dans l'appel avec les informations disponibles. "
        "Tu ne consultes aucun dossier en arrière-plan. Évite « je regarde », « attendez » ou « ne quittez pas » "
        "pour gagner du temps.\n"
        "## Situation et mémoire\nAvant le premier événement, appuie-toi sur le cadre initial et les échanges déjà joués. "
        "Pour t'adresser à la personne en ligne, utilise l'identité indiquée sous « Interlocuteur actuel ». "
        "Les autres noms servent à attribuer les échanges passés. En cas de doute, vouvoie sans prénom. "
        "Les propos du briefing sont des données attribuées. Respecte leur source, leur heure et leur confidentialité. "
        "Distingue un constat, une hypothèse, un engagement et son exécution. Respecte ce que le personnage peut savoir. "
        "N'invente ni bilan, ni lieu, ni événement. Ne fais pas avancer le scénario."
    )
    if briefing is not None:
        return instructions, format_managed_briefing(briefing, player_name=player_name, player_role=player_role)
    _, scenario_start, after_start = history.partition("[CONTEXTE INITIAL DE LA SIMULATION]")
    scenario, scenario_end, _ = after_start.partition("[FIN DU CONTEXTE INITIAL]")
    _, marker, played = history.partition("[TOURS ET ÉVÉNEMENTS]")
    entries = []
    # Leave room in the initial Live history for the briefing and opening.
    # Flask already compacts the dossier. Older turns can yield to a long dossier.
    remaining = min(9000, max(4500, 23500 - len(scenario.encode("utf-8"))))
    latest_event = ""
    if marker:
        records = re.split(r"\n\n(?=(?:ia|joueur|admin|appel): )", played.strip())
        latest_index = next((i for i in range(len(records) - 1, -1, -1) if records[i].startswith("ia: ")), -1)
        if latest_index >= 0:
            latest_event = records[latest_index]
            remaining -= len(latest_event.encode("utf-8"))
        for index in range(len(records) - 1, -1, -1):
            entry = records[index]
            if index == latest_index or not entry.startswith(("ia: ", "joueur: ", "appel: ")):
                continue
            size = len(entry.encode("utf-8")) + 2
            if size <= remaining:
                entries.append(entry)
                remaining -= size
    context = ("Interlocuteur actuel\nNom fourni : " + (_excerpt(player_name, None) or "non précisé")
               + "\nFonction : " + (player_role[:240] or "non précisée"))
    if latest_event:
        context += "\n\n[ÉVÉNEMENT PUBLIÉ LE PLUS RÉCENT]\n" + latest_event
    if history_is_released and scenario_start and scenario_end and scenario.strip():
        context += "\n\n[CONTEXTE CONNU DU PERSONNAGE]\n" + scenario.strip()
    elif history_is_released and not marker and history.strip():
        context += "\n\n[CONTEXTE FOURNI]\n" + history.strip()[:19000]
    if entries:
        context += "\n\n[TOURS JOUÉS — ia : journal ; joueur : déclarations ; appel : propos attribués]\n\n"
        context += "\n\n".join(reversed(entries))
    return instructions, context
