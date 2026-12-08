import math
import os
import sys
import time
import winsound
from pathlib import Path
from statistics import median

# Aide de ChatGPT : explication de l'erreur init.tcl et proposition de correction.
# Ces chemins indiquent à Tkinter où trouver les fichiers Tcl/Tk avant son import.
dossier_tcl = Path(sys.base_prefix) / "tcl"
os.environ["TCL_LIBRARY"] = str(dossier_tcl / "tcl8.6")
os.environ["TK_LIBRARY"] = str(dossier_tcl / "tk8.6")

import tkinter as tk
from tkinter import messagebox

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageTk


# Paramètres des critères de posture, du calibrage et du délai d'alerte.
SEUIL_ANGLE = 15
SEUIL_EPAULES = 10
SEUIL_ALIGNEMENT = 20
SEUIL_AFFAISSEMENT = 20
MARGE_RETOUR_DOS = 5
DUREE_CALIBRAGE = 1.0
NB_ECHANTILLONS_CALIBRAGE = 5
# Petite marge pour éviter les changements d'état près d'un seuil.
MARGE_RETOUR = 3
# Une seconde de posture correcte avant d'autoriser un nouveau son.
DELAI_REARMEMENT = 1.0
DELAI_PAR_DEFAUT = 5

CRITERES = {
    "tete": ("Tête", SEUIL_ANGLE, "tête inclinée"),
    "epaules": ("Épaules", SEUIL_EPAULES, "épaules désalignées"),
    "alignement": (
        "Tête / épaules", SEUIL_ALIGNEMENT, "tête décentrée"
    ),
}

CRITERES_ASSISE = {
    **CRITERES,
    "dos": ("Dos estimé", SEUIL_AFFAISSEMENT, "haut du corps affaissé"),
}

# Aide de ChatGPT : proposition pour retrouver le modèle MediaPipe à côté de main.py.
# Le chemin est calculé à partir du fichier du script, quel que soit le dossier de lancement.
CHEMIN_MODELE = Path(__file__).with_name(
    "pose_landmarker_lite.task"
)


# Convertit les secondes en heures, minutes et secondes pour les compteurs.
def formater_duree(secondes):
    minutes, secondes = divmod(int(secondes), 60)
    heures, minutes = divmod(minutes, 60)

    return f"{heures:02d}:{minutes:02d}:{secondes:02d}"


# Aide de ChatGPT : mise en place de l'avertissement sonore.
# Essaie le son système de Windows en mode asynchrone, puis un bip de secours.
def jouer_son_erreur():
    """Jouer le son d'erreur Windows sans bloquer la vidéo."""
    try:
        winsound.PlaySound(
            "SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC
        )
        return True
    except RuntimeError:
        try:
            winsound.MessageBeep(-1)
            return True
        except RuntimeError:
            print("Son d'erreur indisponible : vérifie la sortie audio.")
            return False


class EvaluationPosture:
    """Évaluer trois indicateurs géométriques avec une caméra de face.
    Ces seuils servent aux essais du prototype. L'axe tête-épaules est
    une approximation d'alignement, pas une mesure anatomique du cou."""

    def __init__(self):
        self.anomalies_precedentes = {
            cle: False for cle in CRITERES
        }

    @staticmethod
    def point_visible(points, numero):
        if points is None or numero >= len(points):
            return False

        # Vérifie la fiabilité du repère et que ses coordonnées sont dans l'image.
        point = points[numero]
        presence = getattr(point, "presence", None)
        return (
            (point.visibility or 0) >= 0.6
            and (presence is None or presence >= 0.6)
            and math.isfinite(point.x)
            and math.isfinite(point.y)
            and 0 <= point.x <= 1
            and 0 <= point.y <= 1
        )

    def actualiser(self, points, largeur, hauteur):
        # Convertit les coordonnées normalisées de MediaPipe en pixels.
        positions = {}
        for numero in (0, 2, 5, 7, 8, 11, 12):
            if self.point_visible(points, numero):
                positions[numero] = (
                    points[numero].x * largeur,
                    points[numero].y * hauteur
                )

        angles = {cle: None for cle in CRITERES}
        centre_tete = None
        cou_estime = None
        paire_tete = None

        # 1. Utiliser les yeux si possible, sinon les oreilles.
        # Le calibrage du dos n'a pas besoin de ces deux paires.
        for paire, ecart_minimal in (((2, 5), 12), ((7, 8), 20)):
            if not all(numero in positions for numero in paire):
                continue
            gauche, droite = (positions[numero] for numero in paire)
            dx = abs(droite[0] - gauche[0])
            dy = abs(droite[1] - gauche[1])
            if dx >= ecart_minimal:
                paire_tete = paire
                angles["tete"] = math.degrees(math.atan2(dy, dx))
                centre_tete = (
                    (gauche[0] + droite[0]) / 2,
                    (gauche[1] + droite[1]) / 2
                )
                break

        # 2. Inclinaison de la ligne entre les épaules.
        if 11 in positions and 12 in positions:
            gauche, droite = positions[11], positions[12]
            dx = abs(droite[0] - gauche[0])
            dy = abs(droite[1] - gauche[1])
            if dx >= 40:
                angles["epaules"] = math.degrees(math.atan2(dy, dx))
                # Le milieu des épaules représente la base estimée du cou.
                cou_estime = (
                    (gauche[0] + droite[0]) / 2,
                    (gauche[1] + droite[1]) / 2
                )

        # 3. Décalage de la tête par rapport au milieu des épaules :
        # mesurer l'écart de cet axe par rapport à la verticale.
        if centre_tete is not None and cou_estime is not None:
            dx = abs(centre_tete[0] - cou_estime[0])
            dy = cou_estime[1] - centre_tete[1]
            if dy >= 20:
                angles["alignement"] = math.degrees(math.atan2(dx, dy))

        etats = {}
        causes = []
        for cle, (_, seuil, cause) in CRITERES.items():
            angle = angles[cle]
            if angle is None:
                etats[cle] = None
                continue

            # Une anomalie déjà présente doit repasser sous un seuil
            # un peu plus bas pour être considérée comme corrigée.
            if self.anomalies_precedentes[cle]:
                seuil -= MARGE_RETOUR

            anomalie = angle > seuil
            etats[cle] = anomalie
            self.anomalies_precedentes[cle] = anomalie
            if anomalie:
                causes.append(cause)

        if causes:
            mauvaise = True
        elif all(etat is False for etat in etats.values()):
            mauvaise = False
        else:
            # Ne pas afficher « bonne posture » si une mesure manque.
            mauvaise = None

        return {
            "angles": angles,
            "etats": etats,
            "causes": causes,
            "mauvaise": mauvaise,
            "positions": positions,
            "centre_tete": centre_tete,
            "cou_estime": cou_estime,
            "paire_tete": paire_tete,
        }


# Aide de ChatGPT : remplacement du calibrage de profil par un calibrage
# de face à partir du nez et des deux épaules, avec les hanches hors du cadre.
class EvaluationAssise:
    """Comparer une posture assise de face à une référence droite.

    L'indicateur d'affaissement utilise uniquement le nez et les épaules.
    Il ne mesure pas la courbure de la colonne. La caméra doit rester fixe.
    """

    def __init__(self):
        self.preparer_calibrage()

    def preparer_calibrage(self):
        self.base = EvaluationPosture()
        self.reference = None
        self.calibrage_en_cours = True
        self.echantillons = []
        self.anomalie_dos = False

    @staticmethod
    def mesurer(points, largeur, hauteur):
        numeros = (0, 11, 12)
        if not all(EvaluationPosture.point_visible(points, n) for n in numeros):
            return None, "Montre ton visage et tes deux épaules à la caméra."

        nez, gauche, droite = (points[n] for n in numeros)
        ecart_epaules = abs(droite.x - gauche.x) * largeur
        if ecart_epaules < 40:
            return None, "Place-toi de face et rapproche un peu la caméra."

        centre_x = (gauche.x + droite.x) * largeur / 2
        centre_y = (gauche.y + droite.y) * hauteur / 2
        # Rapporte la distance verticale nez-épaules à la largeur apparente des épaules.
        distance_visage = (centre_y - nez.y * hauteur) / ecart_epaules
        return {
            "distance_visage": distance_visage,
            "centre_x": centre_x / largeur,
            "centre_y": centre_y / largeur,
            "largeur_epaules": ecart_epaules / largeur,
            "demi_hauteur": hauteur / (2 * largeur),
        }, ""

    def actualiser(self, points, largeur, hauteur, maintenant):
        diagnostic = self.base.actualiser(points, largeur, hauteur)
        diagnostic["angles"]["dos"] = None
        diagnostic["etats"]["dos"] = None
        diagnostic["message"] = (
            "Montre ton visage et tes deux épaules. Temps en pause."
        )
        mesure, message = self.mesurer(points, largeur, hauteur)

        if self.calibrage_en_cours:
            # Garder une courte fenêtre de mesures : une image perdue
            # ne fait pas recommencer tout le calibrage.
            self.echantillons = [
                (instant, m) for instant, m in self.echantillons
                if maintenant - instant <= 3
            ]
            diagnostic["mauvaise"] = None
            if mesure is None:
                diagnostic["message"] = message
                return diagnostic

            if diagnostic["causes"]:
                diagnostic["message"] = (
                    "Pour calibrer : redresse la tête et aligne les épaules."
                )
                return diagnostic

            if mesure["distance_visage"] < 0.15:
                diagnostic["message"] = (
                    "Assieds-toi droite et regarde devant toi pour le calibrage."
                )
                return diagnostic

            self.echantillons.append((maintenant, mesure))
            duree = maintenant - self.echantillons[0][0]
            progression = 100 * min(
                1, duree / DUREE_CALIBRAGE,
                len(self.echantillons) / NB_ECHANTILLONS_CALIBRAGE
            )
            diagnostic["message"] = (
                f"Calibrage assis : {progression:.0f} %. "
                "Reste droite et regarde la caméra."
            )
            if (
                duree >= DUREE_CALIBRAGE
                and len(self.echantillons) >= NB_ECHANTILLONS_CALIBRAGE
            ):
                # Enregistre la médiane de chaque mesure pour former la référence assise droite.
                self.reference = {
                    cle: median(m[cle] for _, m in self.echantillons)
                    for cle in mesure
                }
                self.calibrage_en_cours = False
                self.echantillons = []
                diagnostic["message"] = "Référence assise droite enregistrée."
            return diagnostic

        if mesure is None:
            diagnostic["message"] = message
        else:
            ref = self.reference
            rapport = mesure["largeur_epaules"] / ref["largeur_epaules"]
            if not 0.70 <= rapport <= 1.40:
                diagnostic["message"] = (
                    "Distance à la caméra modifiée : "
                    "reviens à ta place ou clique sur Recalibrer assise droite."
                )
            elif abs(mesure["demi_hauteur"] - ref["demi_hauteur"]) > 0.02:
                diagnostic["message"] = (
                    "Cadrage modifié : clique sur Recalibrer assise droite."
                )
            else:
                # Indice 1 : diminution de la distance visage-épaules.
                rapprochement = 100 * (
                    1 - mesure["distance_visage"] / ref["distance_visage"]
                )
                # Indice 2 : descente des épaules, avec compensation
                # approximative du changement de taille dans l'image.
                hauteur_corrigee = (
                    (mesure["centre_y"] - mesure["demi_hauteur"]) / rapport
                    + ref["demi_hauteur"]
                )
                hauteur_reference = (
                    ref["distance_visage"] * ref["largeur_epaules"]
                )
                descente = 100 * (
                    hauteur_corrigee - ref["centre_y"]
                ) / hauteur_reference
                # Retient le plus grand des deux indices d'affaissement et le borne de 0 à 100.
                score = min(100.0, max(0.0, rapprochement, descente))

                seuil = SEUIL_AFFAISSEMENT
                if self.anomalie_dos:
                    seuil -= MARGE_RETOUR_DOS
                self.anomalie_dos = score > seuil
                diagnostic["angles"]["dos"] = score
                diagnostic["etats"]["dos"] = self.anomalie_dos
                if self.anomalie_dos:
                    diagnostic["causes"].append("haut du corps affaissé")

        if diagnostic["causes"]:
            diagnostic["mauvaise"] = True
        elif all(e is False for e in diagnostic["etats"].values()):
            diagnostic["mauvaise"] = False
        else:
            diagnostic["mauvaise"] = None

        return diagnostic


# Aide de ChatGPT : cumul séparé des durées et exclusion des intervalles
# dont une mesure manque. Le suivi décide aussi du moment de l'alerte.
class SuiviPosture:
    """Gérer les durées et décider quand déclencher une alerte."""

    def __init__(self, delai):
        self.delai = delai

        self.temps_bonne = 0.0
        self.temps_mauvaise = 0.0

        self.instant_precedent = None
        self.posture_precedente = None

        self.debut_mauvaise = None
        self.duree_mauvaise = 0.0
        self.debut_bonne = None
        self.alerte_declenchee = False

    def actualiser(self, mauvaise, maintenant):
        # False = tous les critères sont respectés
        # True = au moins une anomalie mesurée
        # None = mesure indisponible

        # Compter seulement entre deux mesures exploitables
        if (
            self.instant_precedent is not None
            and self.posture_precedente is not None
            and mauvaise is not None
        ):
            ecart = max(
                0.0,
                maintenant - self.instant_precedent
            )

            # Attribue l'intervalle écoulé à l'état de la mesure précédente.
            if self.posture_precedente:
                self.temps_mauvaise += ecart
            else:
                self.temps_bonne += ecart

        self.instant_precedent = maintenant
        self.posture_precedente = mauvaise

        if mauvaise is True:
            self.debut_bonne = None
            if self.debut_mauvaise is None:
                self.debut_mauvaise = maintenant

            self.duree_mauvaise = (
                maintenant - self.debut_mauvaise
            )

            # Aide de ChatGPT : déclenche un seul son après le délai réglé.
            # Une posture correcte maintenue réarme ensuite l'alerte.
            if (
                self.duree_mauvaise >= self.delai
                and not self.alerte_declenchee
            ):
                self.alerte_declenchee = True
                return True

        else:
            self.debut_mauvaise = None
            self.duree_mauvaise = 0.0

            if mauvaise is False:
                if self.debut_bonne is None:
                    self.debut_bonne = maintenant
                if maintenant - self.debut_bonne >= DELAI_REARMEMENT:
                    self.alerte_declenchee = False
            else:
                self.debut_bonne = None
                # Une perte de détection ne doit pas réarmer le son.

        return False


# Aide de ChatGPT : propositions pour l'interface Tkinter, la vidéo,
# les indicateurs de posture, les compteurs et les commandes de calibrage.
class ApplicationPosture:
    def __init__(self, fenetre):
        self.fenetre = fenetre
        self.camera = None
        self.detecteur = None
        self.tache = None
        self.photo = None
        self.actif = False
        self.instant_ms = 0
        self.suivi = SuiviPosture(DELAI_PAR_DEFAUT)
        self.evaluation = EvaluationAssise()

        fenetre.title("Détecteur de posture assise")
        fenetre.resizable(False, False)
        tk.Label(
            fenetre, text="Détecteur de posture assise",
            font=("Arial", 20, "bold")
        ).pack(pady=(12, 4))
        tk.Label(
            fenetre,
            text="Assise de face : visage et deux épaules visibles.",
            font=("Arial", 11)
        ).pack(pady=(0, 4))
        tk.Label(
            fenetre,
            text="Au démarrage, reste droite quelques secondes pour le calibrage.",
            fg="#555555"
        ).pack(pady=(0, 8))

        # Crée le réglage du délai à choisir avant de démarrer la caméra.
        reglages = tk.Frame(fenetre)
        reglages.pack(pady=(0, 8))
        tk.Label(
            reglages, text="Délai avant alerte (1 à 60 secondes) :"
        ).pack(side="left", padx=5)
        self.delai_var = tk.StringVar(value=str(DELAI_PAR_DEFAUT))
        self.saisie_delai = tk.Spinbox(
            reglages, from_=1, to=60, increment=1,
            textvariable=self.delai_var, width=5
        )
        self.saisie_delai.pack(side="left", padx=5)

        # Prépare la zone qui reçoit l'image de la webcam.
        self.zone_video = tk.Canvas(
            fenetre, width=640, height=360,
            bg="#202020", highlightthickness=0
        )
        self.zone_video.pack(padx=15)
        self.image_video = self.zone_video.create_image(320, 180)
        self.texte_attente = self.zone_video.create_text(
            320, 180, text="Clique sur Démarrer",
            fill="white", font=("Arial", 15)
        )

        mesures = tk.Frame(fenetre)
        mesures.pack(pady=(6, 0))
        self.indicateurs = {}
        for cle, (nom, _, _) in CRITERES_ASSISE.items():
            indicateur = tk.Label(
                mesures, text=f"{nom}\nNon mesuré",
                width=22, font=("Arial", 9), fg="#555555"
            )
            indicateur.pack(side="left", padx=2)
            self.indicateurs[cle] = indicateur

        self.etat = tk.Label(
            fenetre, text="Caméra arrêtée",
            font=("Arial", 11), fg="#555555",
            wraplength=620, justify="center"
        )
        self.etat.pack(pady=8)
        self.statistiques = tk.Label(fenetre, font=("Arial", 12))
        self.statistiques.pack(pady=4)
        self.afficher_statistiques()

        tk.Label(
            fenetre,
            text="Temps remis à zéro au démarrage ou au recalibrage.",
            fg="#555555"
        ).pack(pady=(0, 4))
        tk.Label(
            fenetre,
            text="Recalibre si tu déplaces la caméra ou changes la hauteur de la chaise.",
            fg="#555555"
        ).pack(pady=(0, 8))

        boutons = tk.Frame(fenetre)
        boutons.pack(pady=(0, 12))
        self.bouton_demarrer = tk.Button(
            boutons, text="Démarrer", width=12, command=self.demarrer
        )
        self.bouton_demarrer.pack(side="left", padx=4)
        self.bouton_arreter = tk.Button(
            boutons, text="Arrêter", width=12,
            state="disabled", command=self.arreter
        )
        self.bouton_arreter.pack(side="left", padx=4)
        self.bouton_calibrer = tk.Button(
            boutons, text="Recalibrer assise droite", width=23,
            state="disabled", command=self.calibrer
        )
        self.bouton_calibrer.pack(side="left", padx=4)
        tk.Button(
            boutons, text="Tester le son", width=14,
            command=self.tester_son
        ).pack(side="left", padx=4)
        fenetre.protocol("WM_DELETE_WINDOW", self.fermer)

    def afficher_statistiques(self):
        bonne = formater_duree(self.suivi.temps_bonne)
        mauvaise = formater_duree(self.suivi.temps_mauvaise)
        self.statistiques.config(
            text=f"Bonne posture : {bonne}     |     Mauvaise posture : {mauvaise}"
        )

    # Valide le délai, charge le modèle et ouvre la webcam avant de lancer le suivi.
    def demarrer(self):
        if self.actif:
            return
        try:
            delai = int(self.delai_var.get().strip())
            if not 1 <= delai <= 60:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Délai invalide", "Entre un nombre entier entre 1 et 60.",
                parent=self.fenetre
            )
            return

        if not CHEMIN_MODELE.is_file():
            messagebox.showerror(
                "Modèle introuvable",
                "Place pose_landmarker_lite.task à côté de main.py.",
                parent=self.fenetre
            )
            return

        try:
            options = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_buffer=CHEMIN_MODELE.read_bytes()
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1
            )
            self.detecteur = vision.PoseLandmarker.create_from_options(options)
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                raise RuntimeError("Impossible d'ouvrir la caméra.")
        except Exception as erreur:
            self.arreter()
            messagebox.showerror(
                "Erreur au démarrage", str(erreur), parent=self.fenetre
            )
            return

        self.suivi = SuiviPosture(delai)
        self.evaluation = EvaluationAssise()
        self.instant_ms = 0
        self.actif = True
        self.afficher_statistiques()
        self.bouton_demarrer.config(state="disabled")
        self.bouton_arreter.config(state="normal")
        self.bouton_calibrer.config(state="normal")
        self.saisie_delai.config(state="disabled")
        self.zone_video.itemconfigure(self.texte_attente, state="hidden")
        self.actualiser_image()

    # Efface la référence et remet les compteurs à zéro en gardant le délai réglé.
    def calibrer(self):
        if not self.actif:
            return
        self.evaluation.preparer_calibrage()
        self.suivi = SuiviPosture(self.suivi.delai)
        self.afficher_statistiques()
        self.etat.config(
            text="Recalibrage : reste assise droite face à la caméra.",
            fg="#a35a00"
        )

    def tester_son(self):
        if not jouer_son_erreur():
            messagebox.showerror(
                "Son indisponible",
                "Vérifie le volume de Windows et la sortie audio choisie.",
                parent=self.fenetre
            )

    # Évalue les repères détectés et dessine les points et axes sur l'image.
    def analyser_image(self, image, resultat):
        points = resultat.pose_landmarks[0] if resultat.pose_landmarks else None
        hauteur, largeur = image.shape[:2]
        diagnostic = self.evaluation.actualiser(
            points, largeur, hauteur, time.monotonic()
        )
        positions = diagnostic["positions"]
        bleu = (255, 190, 0)

        def pixels(position):
            return (int(position[0]), int(position[1]))

        def couleur(cle):
            etat = diagnostic["etats"][cle]
            return bleu if etat is None else (0, 0, 255) if etat else (0, 200, 0)

        if 0 in positions:
            cv2.circle(image, pixels(positions[0]), 5, bleu, -1)

        paire = diagnostic["paire_tete"]
        if paire is not None:
            pg, pd = (pixels(positions[n]) for n in paire)
            cv2.circle(image, pg, 5, couleur("tete"), -1)
            cv2.circle(image, pd, 5, couleur("tete"), -1)
            cv2.line(image, pg, pd, couleur("tete"), 2)

        if 11 in positions and 12 in positions:
            pg, pd = pixels(positions[11]), pixels(positions[12])
            cv2.circle(image, pg, 6, couleur("epaules"), -1)
            cv2.circle(image, pd, 6, couleur("epaules"), -1)
            cv2.line(image, pg, pd, couleur("epaules"), 2)

        cou = diagnostic["cou_estime"]
        centre_tete = diagnostic["centre_tete"]
        if cou is not None:
            cou = pixels(cou)
            cv2.circle(image, cou, 6, couleur("alignement"), -1)
            if centre_tete is not None:
                cv2.line(
                    image, cou, pixels(centre_tete), couleur("alignement"), 2
                )
            cv2.putText(
                image, "Haut du corps estime",
                (max(5, cou[0]-85), min(hauteur-10, cou[1]+24)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur("dos"), 1
            )
        return diagnostic

    # Lit une image de la caméra, met à jour le diagnostic et rafraîchit l'interface.
    def actualiser_image(self):
        self.tache = None
        if not self.actif:
            return
        try:
            reussite, image = self.camera.read()
            if not reussite:
                raise RuntimeError("Impossible de recevoir une image.")
            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_mp = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=image_rgb
            )
            # Donne à MediaPipe un horodatage strictement croissant pour le mode vidéo.
            self.instant_ms = max(
                self.instant_ms + 1, time.monotonic_ns() // 1_000_000
            )
            resultat = self.detecteur.detect_for_video(image_mp, self.instant_ms)
            diagnostic = self.analyser_image(image, resultat)
            mauvaise = diagnostic["mauvaise"]
            jouer_son = self.suivi.actualiser(mauvaise, time.monotonic())

            for cle, (nom, _, _) in CRITERES_ASSISE.items():
                valeur = diagnostic["angles"][cle]
                anomalie = diagnostic["etats"][cle]
                if valeur is None:
                    detail = "Calibrage..." if cle == "dos" and self.evaluation.calibrage_en_cours else "Non mesuré"
                    teinte = "#555555"
                else:
                    unite = "%" if cle == "dos" else "°"
                    prefixe = "Écart : " if cle == "dos" else ""
                    detail = f"{prefixe}{valeur:.1f}{unite}"
                    teinte = "#c62828" if anomalie else "#157a25"
                self.indicateurs[cle].config(
                    text=f"{nom}\n{detail}", fg=teinte
                )

            if mauvaise is None:
                texte = diagnostic["message"]
                teinte = "#a35a00"
            elif mauvaise is False:
                texte = "Posture correcte selon les quatre indicateurs"
                teinte = "#157a25"
            else:
                causes = ", ".join(diagnostic["causes"])
                if self.suivi.duree_mauvaise < self.suivi.delai:
                    restant = self.suivi.delai - self.suivi.duree_mauvaise
                    texte = f"{causes.capitalize()}\nAvertissement dans {restant:.1f} s"
                    teinte = "#a35a00"
                else:
                    texte = f"ALERTE : {causes}"
                    teinte = "#c62828"

            if jouer_son:
                jouer_son_erreur()
            image_pil = Image.fromarray(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            )
            image_pil.thumbnail((640, 360))
            # Conserve une référence à l'image pour que Tkinter continue à l'afficher.
            self.photo = ImageTk.PhotoImage(image_pil)
            self.zone_video.itemconfigure(self.image_video, image=self.photo)
            self.etat.config(text=texte, fg=teinte)
            self.afficher_statistiques()

        except Exception as erreur:
            self.arreter()
            messagebox.showerror(
                "Erreur pendant la détection", str(erreur), parent=self.fenetre
            )
            return

        # Programme la prochaine mise à jour dans la boucle d'événements de Tkinter.
        self.tache = self.fenetre.after(15, self.actualiser_image)

    # Annule le rafraîchissement, libère la caméra et ferme le détecteur MediaPipe.
    def arreter(self):
        self.actif = False
        if self.tache is not None:
            self.fenetre.after_cancel(self.tache)
            self.tache = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        if self.detecteur is not None:
            self.detecteur.close()
            self.detecteur = None
        self.zone_video.itemconfigure(self.image_video, image="")
        self.photo = None
        self.zone_video.itemconfigure(self.texte_attente, state="normal")
        self.etat.config(text="Caméra arrêtée", fg="#555555")
        for cle, (nom, _, _) in CRITERES_ASSISE.items():
            self.indicateurs[cle].config(
                text=f"{nom}\nCaméra arrêtée", fg="#555555"
            )
        self.bouton_demarrer.config(state="normal")
        self.bouton_arreter.config(state="disabled")
        self.bouton_calibrer.config(state="disabled")
        self.saisie_delai.config(state="normal")

    def fermer(self):
        self.arreter()
        self.fenetre.destroy()


# Crée la fenêtre et démarre la boucle Tkinter quand ce fichier est lancé.
if __name__ == "__main__":
    fenetre = tk.Tk()
    application = ApplicationPosture(fenetre)
    fenetre.mainloop()
