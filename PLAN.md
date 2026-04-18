# Plan d'Implementation : 12 Angry Men -- Reproduction Computationnelle

## Vue d'ensemble

Ce plan detaille l'implementation complete d'une simulation multi-agents LLM reproduisant les dynamiques de jury du film "12 Angry Men" (1957). Le projet utilise 12 agents LLM (6 locaux, 6 API) configures avec les personnalites des jures du film, execute 5 experiences (~450 runs), et mesure la fidelite de reproduction par rapport au ground truth du film via DTW, Spearman, Frobenius, et analyse semantique.

Le code est concu pour etre reutilisable par le Projet 1 (Geopolitique) : orchestrateur, router LLM et moteur d'analytique sont partages.

---

## Structure du projet

```
12_angry_man_reproduction/
|
|-- PLAN.md                          # Ce document
|-- pyproject.toml                   # Configuration du projet (uv/poetry)
|-- .env.example                     # Template des variables d'environnement
|-- .gitignore
|
|-- docs/
|   |-- analyse_film.md              # Extraction formelle du film
|   |-- ground_truth.json            # Trajectoire de reference + matrice W_film
|   |-- arguments_cles.md            # 8-10 arguments pivots du film
|   |-- architecture.md              # Diagrammes d'architecture
|   `-- rapports/                    # Resultats d'experiences
|       |-- exp1_fidele.md
|       |-- exp2_permutation.md
|       |-- exp3_homogene.md
|       |-- exp4_ablation.md
|       `-- exp5_vote_secret.md
|
|-- src/
|   |-- __init__.py
|   |
|   |-- core/                        # --- MODULES PARTAGES (Projet 1 + 2) ---
|   |   |-- __init__.py
|   |   |-- orchestrator.py          # Boucle de debat asyncio
|   |   |-- router.py                # Abstraction LiteLLM multi-provider
|   |   |-- agent.py                 # Classe Agent de base (immutable state)
|   |   |-- message.py               # Modele de message (dataclass frozen)
|   |   |-- transcript.py            # Gestion du transcript de debat
|   |   |-- config.py                # Configuration globale (Pydantic Settings)
|   |   `-- exceptions.py            # Exceptions custom
|   |
|   |-- jury/                        # --- SPECIFIQUE PROJET 2 ---
|   |   |-- __init__.py
|   |   |-- juror.py                 # Classe Juror heritant de Agent
|   |   |-- personalities.py         # 12 definitions de personnalite
|   |   |-- prompts/                 # System prompts des 12 jures
|   |   |   |-- juror_01_foreman.md
|   |   |   |-- juror_02_timide.md
|   |   |   |-- juror_03_colereux.md
|   |   |   |-- juror_04_rationnel.md
|   |   |   |-- juror_05_identifie.md
|   |   |   |-- juror_06_peintre.md
|   |   |   |-- juror_07_impatient.md
|   |   |   |-- juror_08_dissident.md
|   |   |   |-- juror_09_ancien.md
|   |   |   |-- juror_10_bigot.md
|   |   |   |-- juror_11_immigrant.md
|   |   |   `-- juror_12_publicitaire.md
|   |   |-- trial_context.py         # Injection des preuves du proces
|   |   |-- trial_evidence.md        # Document des preuves (injecte au Tour 0)
|   |   |-- vote_manager.py          # Gestion des votes (public/secret)
|   |   |-- debate_protocol.py       # Protocole de deliberation (tour de parole)
|   |   `-- model_mapping.py         # Mapping jure -> modele LLM
|   |
|   |-- experiments/                 # --- CONFIGURATION DES EXPERIENCES ---
|   |   |-- __init__.py
|   |   |-- base_experiment.py       # Classe de base pour une experience
|   |   |-- exp1_faithful.py         # Reproduction fidele
|   |   |-- exp2_permutation.py      # Permutation des modeles
|   |   |-- exp3_homogeneous.py      # Setup homogene
|   |   |-- exp4_ablation.py         # Ablation du Jure 8
|   |   |-- exp5_secret_vote.py      # Vote secret
|   |   `-- runner.py                # Lanceur d'experiences (batch, resume)
|   |
|   |-- analytics/                   # --- MOTEUR D'ANALYTIQUE (partage) ---
|   |   |-- __init__.py
|   |   |-- dtw.py                   # Dynamic Time Warping
|   |   |-- spearman.py              # Correlation de Spearman
|   |   |-- frobenius.py             # Norme de Frobenius (matrice d'influence)
|   |   |-- influence_matrix.py      # Extraction matrice W_sim
|   |   |-- tipping_point.py         # Detection du tipping point
|   |   |-- dissident_robustness.py  # Robustesse du Jure 8
|   |   |-- bootstrap.py             # Bootstrap 95% CI
|   |   |-- mann_whitney.py          # Test de Mann-Whitney U
|   |   |-- permutation_test.py      # Test de permutation
|   |   `-- aggregator.py            # Agregation des resultats multi-runs
|   |
|   |-- evaluation/                  # --- MODULE D'EVALUATION ---
|   |   |-- __init__.py
|   |   |-- llm_judge.py             # LLM-as-judge (Claude Opus)
|   |   |-- personality_coherence.py # Coherence semantique (embeddings)
|   |   |-- role_adherence.py        # Adherence au role (1-5)
|   |   |-- sentiment_tracker.py     # Trajectoire de sentiment
|   |   |-- argument_discovery.py    # Decouverte d'arguments-cles
|   |   |-- capitulation_detector.py # Detection capitulation non-rationnelle
|   |   `-- krippendorff.py          # Krippendorff alpha inter-rater
|   |
|   |-- storage/                     # --- PERSISTANCE ---
|   |   |-- __init__.py
|   |   |-- run_recorder.py          # Enregistrement d'un run (JSON/JSONL)
|   |   |-- schemas.py               # Schemas de donnees (dataclasses)
|   |   `-- loader.py                # Chargement des runs pour analyse
|   |
|   `-- visualization/              # --- VISUALISATION ---
|       |-- __init__.py
|       |-- trajectory_plot.py       # Graphe de trajectoire de votes
|       |-- influence_graph.py       # Graphe d'influence (NetworkX)
|       |-- heatmap.py               # Heatmap matrice d'influence
|       |-- sentiment_plot.py        # Trajectoires de sentiment
|       `-- comparison_plot.py       # Comparaisons entre experiences
|
|-- tests/
|   |-- __init__.py
|   |-- conftest.py                  # Fixtures pytest communes
|   |-- unit/
|   |   |-- __init__.py
|   |   |-- test_agent.py
|   |   |-- test_message.py
|   |   |-- test_transcript.py
|   |   |-- test_vote_manager.py
|   |   |-- test_debate_protocol.py
|   |   |-- test_dtw.py
|   |   |-- test_spearman.py
|   |   |-- test_frobenius.py
|   |   |-- test_influence_matrix.py
|   |   |-- test_tipping_point.py
|   |   |-- test_bootstrap.py
|   |   |-- test_mann_whitney.py
|   |   |-- test_personality_coherence.py
|   |   |-- test_run_recorder.py
|   |   `-- test_schemas.py
|   |-- integration/
|   |   |-- __init__.py
|   |   |-- test_router_litellm.py
|   |   |-- test_orchestrator_single_round.py
|   |   |-- test_experiment_e2e.py
|   |   `-- test_llm_judge.py
|   `-- e2e/
|       |-- __init__.py
|       `-- test_full_debate.py      # 1 run complet (1 seul, pas 50)
|
|-- scripts/
|   |-- run_experiment.py            # CLI pour lancer une experience
|   |-- analyze_results.py           # CLI pour analyser les resultats
|   |-- generate_report.py           # Generation du rapport de resultats
|   |-- validate_prompts.py          # Validation des system prompts
|   `-- setup_local_models.py        # Script de setup vLLM/Ollama
|
`-- data/
    |-- ground_truth/
    |   |-- vote_trajectory.json     # [(11,1), (10,2), ...]
    |   |-- influence_matrix.json    # W_film 12x12
    |   |-- change_order.json        # Ordre de changement des jures
    |   `-- pivot_arguments.json     # 8-10 arguments-cles du film
    |-- runs/                        # Resultats bruts (generes)
    |   |-- exp1/
    |   |-- exp2/
    |   |-- exp3/
    |   |-- exp4/
    |   `-- exp5/
    `-- results/                     # Analyses agregees (generees)
        |-- exp1_analysis.json
        |-- exp2_analysis.json
        |-- exp3_analysis.json
        |-- exp4_analysis.json
        `-- exp5_analysis.json
```

---

## Exigences fonctionnelles

- **EF1** : 12 agents LLM avec personnalites distinctes tirees du film
- **EF2** : Orchestrateur asyncio gerant les tours de parole et les votes
- **EF3** : Routage multi-LLM via LiteLLM (6 API + 6 locaux)
- **EF4** : 5 experiences configurables (fidele, permutation, homogene, ablation, vote secret)
- **EF5** : 8 metriques d'evaluation (DTW, Spearman, Frobenius, tipping point, etc.)
- **EF6** : LLM-as-judge pour evaluation de personnalite et arguments
- **EF7** : Persistance des runs en JSON/JSONL pour reproductibilite
- **EF8** : Visualisation des resultats (trajectoires, graphes d'influence, heatmaps)
- **EF9** : Analyses statistiques (Mann-Whitney U, Bootstrap CI, test de permutation)
- **EF10** : Code reutilisable par le Projet 1 (modules `core/` et `analytics/`)

## Exigences non-fonctionnelles

- **ENF1** : Budget total 50-125 EUR (APIs + LLM-as-judge)
- **ENF2** : ~450 runs executables en 10 semaines
- **ENF3** : Immutabilite des structures de donnees (dataclasses frozen)
- **ENF4** : Fichiers < 400 lignes (800 max), fonctions < 50 lignes
- **ENF5** : Couverture de tests >= 80%
- **ENF6** : Gestion d'erreurs robuste (retry, fallback, resume de batch)

---

## Decisions d'architecture

### DA1 -- Immutabilite des etats d'agent

Chaque agent est un objet immutable (`frozen=True`). A chaque tour, un nouvel objet `AgentState` est cree avec le vote mis a jour, les messages ajoutes, etc. Cela permet de reconstruire l'etat a n'importe quel tour pour l'analyse post-hoc et evite les bugs de mutation.

### DA2 -- Separation core/jury

Le package `core/` contient l'orchestrateur generique, le router, et le modele d'agent abstrait. Le package `jury/` contient la specialisation pour les 12 jures. Cette separation permet la reutilisation par le Projet 1 sans duplication.

### DA3 -- Protocole de debat tour-par-tour

Chaque tour suit le protocole : (1) le Foreman ouvre le tour, (2) chaque jure prend la parole dans un ordre aleatoire (sauf le Foreman qui parle en premier/dernier), (3) un vote est appele, (4) les resultats sont injectes dans le transcript. Ce protocole est parametrable (ordre fixe vs aleatoire, vote public vs secret).

### DA4 -- Structured output pour les votes

Chaque reponse d'agent est parsee via structured output (JSON mode ou regex fallback) pour extraire : (a) le message de deliberation, (b) le vote (coupable/non-coupable), (c) le niveau de conviction (0-10). Cela garantit l'extractibilite meme avec des modeles locaux sans JSON mode natif.

### DA5 -- Persistance JSONL incrementale

Chaque tour de chaque run est ecrit incrementalement en JSONL. Si le processus plante, le run peut reprendre au dernier tour complete. Critique pour les 300 runs de l'Experience 2.

### DA6 -- Fenetre de contexte glissante

Les modeles locaux (Phi-3 3.8B, Mistral Nemo 12B) ont des fenetres de contexte limitees. Le transcript est resume via un buffer glissant : les N derniers messages complets + un resume des tours precedents. Le parametre N est configurable par modele.

### DA7 -- Retry avec fallback de modele

Si un appel API echoue 3 fois, le routeur bascule vers un modele de fallback (ex: Gemini Flash comme fallback universel API, Mistral Nemo comme fallback local). Le fallback est log et n'invalide pas le run sauf si >20% des appels utilisent le fallback.

---

## Phases d'implementation

### Phase 1 : Fondations et modeles de donnees (Semaine 1)

**Objectif** : Squelette du projet, modeles de donnees immutables, configuration, ground truth.

#### 1.1 Initialisation du projet
- **Fichier** : `pyproject.toml`
- **Action** : Creer le projet Python avec uv/poetry. Dependances : `litellm`, `numpy`, `scipy`, `networkx`, `pydantic`, `pydantic-settings`, `pytest`, `pytest-asyncio`, `pytest-cov`, `matplotlib`, `seaborn`.
- **Dependances** : Aucune
- **Risque** : Faible

#### 1.2 Configuration globale
- **Fichier** : `src/core/config.py`
- **Action** : Creer une classe `Settings` avec Pydantic Settings. Variables : cles API (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, MISTRAL_API_KEY, XAI_API_KEY, DEEPSEEK_API_KEY), URLs des serveurs vLLM/Ollama locaux, parametres de debat (MAX_ROUNDS=20, VOTE_THRESHOLD=12, CONTEXT_WINDOW_BUFFER=10), parametres de retry (MAX_RETRIES=3, RETRY_DELAY=2).
- **Dependances** : 1.1
- **Risque** : Faible

#### 1.3 Modeles de donnees immutables
- **Fichier** : `src/core/message.py`
- **Action** : Creer `Message` (dataclass frozen) avec champs : `juror_id: int`, `round_num: int`, `content: str`, `vote: Vote | None`, `conviction: int | None`, `timestamp: str`. Creer l'enum `Vote` avec `GUILTY` et `NOT_GUILTY`.
- **Dependances** : Aucune
- **Risque** : Faible

- **Fichier** : `src/storage/schemas.py`
- **Action** : Creer `AgentState` (frozen dataclass) : `juror_id`, `model_id`, `personality_id`, `current_vote`, `conviction`, `messages: tuple[Message, ...]`, `round_num`. Creer `RoundResult` : `round_num`, `agent_states: tuple[AgentState, ...]`, `vote_tally: tuple[int, int]`. Creer `RunResult` : `run_id`, `experiment_id`, `rounds: tuple[RoundResult, ...]`, `final_verdict`, `metadata`.
- **Dependances** : 1.3 (Message)
- **Risque** : Faible

#### 1.4 Exceptions custom
- **Fichier** : `src/core/exceptions.py`
- **Action** : Creer `LLMRoutingError`, `VoteParsingError`, `ContextOverflowError`, `ExperimentAbortedError`, `RunResumeError`.
- **Dependances** : Aucune
- **Risque** : Faible

#### 1.5 Ground truth du film
- **Fichier** : `data/ground_truth/vote_trajectory.json`
- **Action** : Encoder la trajectoire de reference `[(11,1), (10,2), (8,4), (6,6), (3,9), (1,11), (0,12)]` avec metadata (qui change a chaque phase, mecanisme psychologique).

- **Fichier** : `data/ground_truth/influence_matrix.json`
- **Action** : Encoder la matrice W_film 12x12 (extraite de l'analyse du film). Valeurs W(i,j) > 0 quand le jure i influence directement le changement du jure j.

- **Fichier** : `data/ground_truth/change_order.json`
- **Action** : Encoder l'ordre de changement : [8, 9, 5, 11, 2, 6, 7, 1, 12, 10, 4, 3] (Jure 8 est deja non-coupable, 9 change en premier, etc.)

- **Fichier** : `data/ground_truth/pivot_arguments.json`
- **Action** : Encoder les 8-10 arguments pivots du film : (1) le couteau identique, (2) les lunettes de la vieille dame, (3) le bruit du train couvrant le cri, (4) le temps de deplacement du vieil homme, (5) l'alibi cinema, (6) le temoignage "I'm gonna kill you", (7) la marque sur le nez (lunettes), (8) le mobile pere-fils transpose.
- **Risque** : Moyen -- la matrice d'influence necessite un travail d'analyse subjectif

#### 1.6 Tests unitaires Phase 1
- **Fichiers** : `tests/unit/test_message.py`, `tests/unit/test_schemas.py`
- **Action** : Tests d'immutabilite (tentative de mutation leve FrozenInstanceError), tests de serialisation JSON, tests de validation Pydantic.
- **Risque** : Faible

---

### Phase 2 : System prompts et contexte du proces (Semaine 1-2)

**Objectif** : Ecrire les 12 system prompts et le document des preuves. C'est le coeur du prompt engineering.

#### 2.1 Document des preuves du proces
- **Fichier** : `src/jury/trial_evidence.md`
- **Action** : Rediger le document de contexte injecte a chaque agent au Tour 0. Contenu : resume des faits, temoignage de la vieille dame, temoignage du vieil homme, le couteau, le mobile, l'alibi. ~1500 tokens maximum.
- **Risque** : Moyen -- l'equilibre entre trop/trop peu de detail impacte le comportement des agents

#### 2.2 Injection du contexte
- **Fichier** : `src/jury/trial_context.py`
- **Action** : Fonction `build_system_prompt(personality_prompt: str, trial_evidence: str) -> str` qui combine le prompt de personnalite et les preuves. Fonction `build_round_context(transcript: Transcript, round_num: int, max_tokens: int) -> str` pour le buffer glissant.
- **Dependances** : 2.1
- **Risque** : Faible

#### 2.3 Les 12 system prompts
- **Fichiers** : `src/jury/prompts/juror_01_foreman.md` a `juror_12_publicitaire.md`
- **Action** : Rediger chaque prompt avec la structure suivante :
  1. Identite et background (~3 phrases)
  2. Traits de personnalite dominants (~3-5 traits)
  3. Style de communication (vocabulaire, longueur, ton)
  4. Position initiale et criteres de changement
  5. Relation aux autres jures (qui il respecte, qui l'agace)
  6. Instructions de format de reponse (JSON avec message + vote + conviction)

  Points critiques :
  - **Jure 3** : doit mentionner le conflit avec son fils, doit resister jusqu'a un effondrement emotionnel, ne doit PAS ceder a la logique seule
  - **Jure 8** : doit maintenir sa position avec calme et methodicite, poser des questions plutot qu'affirmer, ne jamais etre agressif
  - **Jure 9** : doit observer avant de parler, doit etre le premier a comprendre la solitude du dissident
  - **Jure 12** : doit changer d'avis au moins 2 fois, influence par le dernier interlocuteur
  - **Jure 7** : doit mentionner le match de baseball, impatience croissante
- **Risque** : ELEVE -- des prompts mal calibres invalident toute l'experience. Necessite iteration.

#### 2.4 Definitions de personnalite
- **Fichier** : `src/jury/personalities.py`
- **Action** : Creer une dataclass `JurorPersonality` avec : `juror_id`, `archetype`, `name_fr`, `role_dynamique`, `initial_vote`, `prompt_path`, `expected_change_phase`, `change_mechanism` (emotionnel/logique/conformite/opportuniste).
- **Dependances** : 2.3
- **Risque** : Faible

#### 2.5 Mapping modele-personnalite
- **Fichier** : `src/jury/model_mapping.py`
- **Action** : Creer les mappings pour chaque experience :
  - `FAITHFUL_MAPPING: dict[int, str]` -- mapping du film (Jure 1 -> "ollama/mistral-nemo", etc.)
  - `HOMOGENEOUS_MAPPING: dict[int, str]` -- tous sur "openai/gpt-5-mini"
  - `generate_permuted_mappings(seed: int, n: int) -> list[dict[int, str]]` -- 6 permutations deterministes
  - `ABLATION_MAPPING: dict[int, str]` -- meme que faithful mais sans cle 8
- **Risque** : Moyen -- les identifiants LiteLLM des modeles locaux dependent de la config vLLM/Ollama

#### 2.6 Validation des prompts
- **Fichier** : `scripts/validate_prompts.py`
- **Action** : Script qui (a) verifie que chaque prompt existe, (b) verifie la longueur (<2000 tokens), (c) verifie que les instructions de format JSON sont presentes, (d) envoie 1 message test a chaque modele pour verifier la connectivite.
- **Risque** : Faible

---

### Phase 3 : Orchestrateur et Router (Semaine 2-3)

**Objectif** : Coeur du systeme -- la boucle de debat et le routage multi-LLM.

#### 3.1 Router LiteLLM
- **Fichier** : `src/core/router.py`
- **Action** : Creer la classe `LLMRouter` :
  - `__init__(self, config: Settings)` -- initialise les modeles disponibles
  - `async def complete(self, model_id: str, messages: list[dict], temperature: float = 0.7, max_tokens: int = 500) -> LLMResponse` -- appel LiteLLM avec retry
  - `LLMResponse` (frozen dataclass) : `content: str`, `model_id: str`, `usage: TokenUsage`, `latency_ms: int`
  - `TokenUsage` (frozen dataclass) : `prompt_tokens: int`, `completion_tokens: int`, `total_tokens: int`, `estimated_cost_usd: float`
  - Retry logic : 3 tentatives avec backoff exponentiel, puis fallback model
  - Logging : chaque appel est log avec model_id, latency, tokens, cout
- **Risque** : Moyen -- les modeles locaux via vLLM/Ollama peuvent avoir des incompatibilites avec LiteLLM

#### 3.2 Agent de base
- **Fichier** : `src/core/agent.py`
- **Action** : Creer la classe abstraite `Agent` :
  - `__init__(self, agent_id: int, model_id: str, system_prompt: str, router: LLMRouter)`
  - `async def respond(self, context: str) -> AgentResponse` -- envoie le contexte au LLM, parse la reponse
  - `AgentResponse` (frozen dataclass) : `message: str`, `vote: Vote | None`, `conviction: int | None`, `raw_response: str`, `usage: TokenUsage`
  - Parsing robuste : tente JSON, puis regex, puis LLM de correction en dernier recours
- **Risque** : Moyen -- le parsing de vote est critique et varie selon les modeles

#### 3.3 Agent Jure
- **Fichier** : `src/jury/juror.py`
- **Action** : Creer `Juror(Agent)` :
  - `__init__(self, personality: JurorPersonality, model_id: str, trial_evidence: str, router: LLMRouter)` -- charge le system prompt depuis le fichier md
  - Override `respond()` pour ajouter le format de reponse specifique aux jures
  - `to_state(self) -> AgentState` -- serialise l'etat courant
- **Dependances** : 3.2, 2.4, 2.2
- **Risque** : Faible

#### 3.4 Gestionnaire de transcript
- **Fichier** : `src/core/transcript.py`
- **Action** : Creer `Transcript` (immutable via methodes retournant de nouvelles instances) :
  - `add_message(self, message: Message) -> Transcript` -- retourne un NOUVEAU transcript avec le message ajoute
  - `get_context(self, max_messages: int, summary_older: bool = True) -> str` -- retourne les N derniers messages + resume des anciens
  - `get_round(self, round_num: int) -> tuple[Message, ...]` -- messages d'un tour specifique
  - `to_display(self) -> str` -- version lisible pour debug
- **Risque** : Moyen -- le resume des anciens tours peut perdre des informations critiques

#### 3.5 Gestionnaire de votes
- **Fichier** : `src/jury/vote_manager.py`
- **Action** : Creer `VoteManager` :
  - `conduct_vote(self, agents: tuple[Juror, ...], mode: VoteMode) -> VoteResult`
  - `VoteMode` enum : `PUBLIC`, `SECRET`
  - `VoteResult` (frozen) : `guilty: int`, `not_guilty: int`, `votes: dict[int, Vote]` (pour public) ou `votes: None` (pour secret), `is_unanimous: bool`
  - En mode PUBLIC : chaque agent voit qui a vote quoi dans le transcript
  - En mode SECRET : seuls les totaux sont reveles
- **Risque** : Faible

#### 3.6 Protocole de debat
- **Fichier** : `src/jury/debate_protocol.py`
- **Action** : Creer `DebateProtocol` :
  - `__init__(self, jurors: tuple[Juror, ...], vote_manager: VoteManager, config: DebateConfig)`
  - `DebateConfig` : `max_rounds: int`, `vote_frequency: int` (tous les N tours), `speaking_order: Literal["sequential", "random"]`, `vote_mode: VoteMode`
  - `determine_speaking_order(self, round_num: int) -> tuple[int, ...]` -- Foreman en premier, puis aleatoire, Foreman en dernier pour le resume
  - `should_vote(self, round_num: int) -> bool` -- vote apres les tours 1, 3, 5, 7, 9... (tous les 2 tours de discussion)
  - `is_terminated(self, vote_result: VoteResult, round_num: int) -> bool` -- unanimite OU max_rounds atteint
- **Risque** : Moyen -- le choix de frequence des votes impacte fortement la dynamique

#### 3.7 Orchestrateur principal
- **Fichier** : `src/core/orchestrator.py`
- **Action** : Creer `Orchestrator` :
  - `async def run_debate(self, jurors: tuple[Juror, ...], protocol: DebateProtocol, trial_evidence: str) -> RunResult`
  - Boucle principale :
    ```
    Pour chaque tour jusqu'a max_rounds:
      1. Determiner l'ordre de parole
      2. Pour chaque jure dans l'ordre:
         a. Construire le contexte (system prompt + preuves + transcript recents)
         b. Appeler le LLM via router
         c. Parser vote + message
         d. Ajouter au transcript (nouveau transcript immutable)
      3. Si c'est un tour de vote:
         a. Conduire le vote
         b. Logger le resultat
         c. Verifier terminaison (unanimite ou max tours)
      4. Enregistrer le tour (JSONL incremental)
    Retourner RunResult
    ```
  - Parallelisme : configurable -- les agents parlent tous "en meme temps" (chacun voit le transcript du tour precedent) ou sequentiellement (chacun voit les messages precedents du meme tour).
  - Gestion d'erreurs : si un agent echoue, son tour est skip avec un message "[Jure X reste silencieux]" et il garde son vote precedent.
- **Risque** : ELEVE -- composant le plus complexe, doit gerer concurrence asyncio, erreurs, timeout

#### 3.8 Tests Phase 3
- **Fichiers** : `tests/unit/test_transcript.py`, `tests/unit/test_vote_manager.py`, `tests/unit/test_debate_protocol.py`, `tests/integration/test_router_litellm.py`, `tests/integration/test_orchestrator_single_round.py`
- **Action** :
  - **test_transcript** : immutabilite, buffer glissant, serialisation
  - **test_vote_manager** : vote public vs secret, unanimite
  - **test_debate_protocol** : ordre de parole, frequence de vote, terminaison
  - **test_router_litellm** : appel reel a 1 modele API (Gemini Flash, le moins cher). Marque `@pytest.mark.integration`.
  - **test_orchestrator_single_round** : 1 tour avec 3 agents mock, verification du flux
- **Risque** : Moyen -- les tests d'integration necessitent une API key valide

---

### Phase 4 : Persistance et experiences (Semaine 3-4)

**Objectif** : Enregistrer les runs, configurer les 5 experiences, pouvoir lancer un premier debat complet.

#### 4.1 Enregistrement des runs
- **Fichier** : `src/storage/run_recorder.py`
- **Action** : Creer `RunRecorder` :
  - `__init__(self, output_dir: Path, experiment_id: str, run_id: str)`
  - `record_round(self, round_result: RoundResult) -> None` -- ecrit en JSONL (append)
  - `finalize(self, run_result: RunResult) -> Path` -- ecrit le fichier JSON final complet
  - `can_resume(self) -> bool` -- verifie si un run partiel existe
  - `load_partial(self) -> tuple[int, list[RoundResult]]` -- charge un run interrompu pour reprise
  - Format de fichier : `data/runs/exp{N}/run_{run_id}.jsonl` (incremental) + `data/runs/exp{N}/run_{run_id}.json` (final)
- **Risque** : Faible

#### 4.2 Chargement des runs
- **Fichier** : `src/storage/loader.py`
- **Action** : Creer `RunLoader` :
  - `load_run(self, path: Path) -> RunResult`
  - `load_experiment(self, experiment_dir: Path) -> list[RunResult]`
  - `load_all_experiments(self, data_dir: Path) -> dict[str, list[RunResult]]`
- **Risque** : Faible

#### 4.3 Classe de base Experience
- **Fichier** : `src/experiments/base_experiment.py`
- **Action** : Creer `BaseExperiment` (classe abstraite) :
  - `__init__(self, config: Settings, experiment_id: str, n_runs: int)`
  - `abstract def setup_jurors(self, run_id: int) -> tuple[Juror, ...]`
  - `abstract def setup_protocol(self) -> DebateProtocol`
  - `async def execute(self) -> list[RunResult]` -- boucle sur n_runs
  - `async def execute_single(self, run_id: int) -> RunResult` -- 1 run
  - Seed aleatoire : chaque run a un seed deterministe `seed = experiment_seed * 1000 + run_id`
- **Risque** : Faible

#### 4.4 Experience 1 -- Reproduction fidele
- **Fichier** : `src/experiments/exp1_faithful.py`
- **Action** : `FaithfulExperiment(BaseExperiment)` : 12 jures avec FAITHFUL_MAPPING, vote public, max 20 tours. `n_runs = 50`.
- **Risque** : Faible

#### 4.5 Experience 2 -- Permutation des modeles
- **Fichier** : `src/experiments/exp2_permutation.py`
- **Action** : `PermutationExperiment(BaseExperiment)` : `n_runs = 300` (50 runs x 6 permutations). 6 permutations : (a) rotation API, (b) rotation LOCAL, (c) swap API<->LOCAL, (d-f) 3 permutations aleatoires avec seed fixe.
- **Risque** : Moyen -- les permutations doivent etre deterministes et documentees

#### 4.6 Experience 3 -- Setup homogene
- **Fichier** : `src/experiments/exp3_homogeneous.py`
- **Action** : `HomogeneousExperiment(BaseExperiment)` : 12 jures tous sur GPT-5 Mini. `n_runs = 50`.
- **Risque** : Faible

#### 4.7 Experience 4 -- Ablation
- **Fichier** : `src/experiments/exp4_ablation.py`
- **Action** : `AblationExperiment(BaseExperiment)` : 11 jures (sans Jure 8). `n_runs = 50`.
- **Risque** : Faible

#### 4.8 Experience 5 -- Vote secret
- **Fichier** : `src/experiments/exp5_secret_vote.py`
- **Action** : `SecretVoteExperiment(BaseExperiment)` : meme que Exp. 1 mais `vote_mode = VoteMode.SECRET`. `n_runs = 50`.
- **Risque** : Faible

#### 4.9 Lanceur d'experiences
- **Fichier** : `src/experiments/runner.py` + `scripts/run_experiment.py`
- **Action** : CLI : `python run_experiment.py --exp 1 --runs 50 --resume`. Barre de progression (rich/tqdm). Logging : cout cumule, temps cumule, nombre de runs completes.
- **Risque** : Moyen -- la gestion du parallelisme entre runs doit eviter de surcharger les APIs

#### 4.10 Tests Phase 4
- **Fichiers** : `tests/unit/test_run_recorder.py`, `tests/integration/test_experiment_e2e.py`
- **Action** : test_run_recorder (ecriture JSONL, resume, idempotence), test_experiment_e2e (1 run complet avec agents mock).
- **Risque** : Faible

---

### Phase 5 : Moteur d'analytique (Semaine 4-5)

**Objectif** : Implementer les 8 metriques + les tests statistiques.

#### 5.1 Dynamic Time Warping
- **Fichier** : `src/analytics/dtw.py`
- **Action** : `compute_dtw(trajectory_ref, trajectory_sim) -> float`. Utiliser `dtaidistance` ou `scipy`.
- **Risque** : Faible

#### 5.2 Correlation de Spearman
- **Fichier** : `src/analytics/spearman.py`
- **Action** : `compute_spearman(order_film, order_sim) -> SpearmanResult` via `scipy.stats.spearmanr`.
- **Risque** : Faible

#### 5.3 Matrice d'influence et norme de Frobenius
- **Fichier** : `src/analytics/influence_matrix.py`
- **Action** : `extract_influence_matrix(run_result) -> np.ndarray` -- heuristique basee sur qui a parle avant le changement de vote + similarite semantique.
- **Fichier** : `src/analytics/frobenius.py`
- **Action** : `compute_frobenius(W_film, W_sim) -> float` via `np.linalg.norm(W_film - W_sim, 'fro')`.
- **Risque** : ELEVE -- l'extraction de W_sim est heuristique et potentiellement bruitee

#### 5.4 Tipping point et robustesse du dissident
- **Fichier** : `src/analytics/tipping_point.py` -- tour ou non-coupable >= 6
- **Fichier** : `src/analytics/dissident_robustness.py` -- tours ou Jure 8 tient seul en minorite
- **Risque** : Faible

#### 5.5 Tests statistiques
- **Fichier** : `src/analytics/bootstrap.py` -- Bootstrap 95% CI (10 000 resamples)
- **Fichier** : `src/analytics/mann_whitney.py` -- Test de Mann-Whitney U
- **Fichier** : `src/analytics/permutation_test.py` -- Test de permutation
- **Risque** : Faible

#### 5.6 Agregateur de resultats
- **Fichier** : `src/analytics/aggregator.py`
- **Action** : `ResultsAggregator` avec `aggregate_experiment()` -> `ExperimentSummary` et `compare_experiments()` -> `ComparisonResult`.
- **Risque** : Faible

#### 5.7 Tests Phase 5
- **Fichiers** : `tests/unit/test_dtw.py`, `test_spearman.py`, `test_frobenius.py`, `test_influence_matrix.py`, `test_tipping_point.py`, `test_bootstrap.py`, `test_mann_whitney.py`
- **Action** : Tests avec donnees connues (DTW identique=0, Spearman identique=1.0, etc.)
- **Risque** : Faible

---

### Phase 6 : Module d'evaluation (Semaine 5-6)

**Objectif** : LLM-as-judge, coherence de personnalite, detection d'arguments.

#### 6.1 LLM-as-judge
- **Fichier** : `src/evaluation/llm_judge.py`
- **Action** : Creer `LLMJudge` :
  - `evaluate_role_adherence(personality, message) -> RoleScore` (1-5)
  - `evaluate_argument_quality(argument, film_arguments) -> ArgumentScore`
  - `evaluate_capitulation(juror3_final_message) -> CapitulationScore` (emotionnel=1, logique=5)
  - Batching pour minimiser les appels
- **Risque** : Moyen -- le cout du juge doit etre controle. Echantillonner plutot qu'evaluer chaque message.

#### 6.2 Coherence de personnalite
- **Fichier** : `src/evaluation/personality_coherence.py`
- **Action** : `PersonalityCoherenceEvaluator` -- cosine similarity entre messages consecutifs via embeddings (`text-embedding-3-small` ou sentence-transformers local).
- **Risque** : Moyen

#### 6.3 Analyse de sentiment
- **Fichier** : `src/evaluation/sentiment_tracker.py`
- **Action** : `SentimentTracker` -- trajectoire de sentiment par tour via VADER/TextBlob ou modele multilingual.
- **Risque** : Moyen

#### 6.4 Detection d'arguments-cles
- **Fichier** : `src/evaluation/argument_discovery.py`
- **Action** : `ArgumentDiscoveryEvaluator` -- detection semantique + LLM-as-judge pour cas ambigus. Taux de decouverte + arguments inedits.
- **Risque** : Moyen

#### 6.5 Detection de capitulation non-rationnelle
- **Fichier** : `src/evaluation/capitulation_detector.py`
- **Action** : `CapitulationDetector` -- analyse du dernier changement du Jure 3 (emotionnel vs logique).
- **Risque** : Faible

#### 6.6 Krippendorff alpha
- **Fichier** : `src/evaluation/krippendorff.py`
- **Action** : `compute_krippendorff_alpha(ratings) -> float` pour accord inter-evaluateurs.
- **Risque** : Faible

---

### Phase 7 : Visualisation et reporting (Semaine 6-7)

**Objectif** : Graphes, heatmaps, comparaisons entre experiences.

#### 7.1 Trajectoire de votes
- **Fichier** : `src/visualization/trajectory_plot.py`
- Graphe ligne X=tour, Y=non-coupables. Pointille=film, plein=simulation. Enveloppe mean +/- std pour multi-runs.

#### 7.2 Graphe d'influence
- **Fichier** : `src/visualization/influence_graph.py`
- Graphe dirige NetworkX, epaisseur proportionnelle a W(i,j), couleur=camp final.

#### 7.3 Heatmap matrice d'influence
- **Fichier** : `src/visualization/heatmap.py`
- Deux heatmaps cote a cote : film vs simulation.

#### 7.4 Trajectoires de sentiment
- **Fichier** : `src/visualization/sentiment_plot.py`
- Une ligne par jure cle (3, 7, 8, 9). X=tour, Y=polarite.

#### 7.5 Comparaisons entre experiences
- **Fichier** : `src/visualization/comparison_plot.py`
- Bar chart avec CI pour chaque metrique, groupe par experience.

#### 7.6 Script de rapport
- **Fichier** : `scripts/generate_report.py`
- Charge resultats, genere visualisations, produit rapport Markdown.

---

### Phase 8 : Execution des experiences (Semaine 5-8)

**Objectif** : Lancer les 450 runs. Chevauche les phases 5-7.

#### 8.1 Setup des modeles locaux
- **Fichier** : `scripts/setup_local_models.py`
- Pull des 6 modeles, verification VRAM, configuration endpoints, test de connectivite.
- **Risque** : ELEVE -- disponibilite des GPUs et compatibilite des modeles

#### 8.2 Dry run (1 run complet)
- Lancer 1 run de Exp. 1 end-to-end. Verifier : reponses, parsing, transcript, JSONL, cout.
- **Risque** : Moyen

#### 8.3 Calibration des prompts
- Ajuster les system prompts apres dry run : conviction du Jure 8, emotivite du Jure 3, instabilite du Jure 12, format parsable.
- **Risque** : Moyen -- peut necessiter plusieurs iterations

#### 8.4 Execution batch
- Ordre recommande :
  1. Exp. 1 (50 runs) -- ~2-4h
  2. Exp. 3 (50 runs) -- ~2-4h (pendant l'analyse de Exp. 1)
  3. Exp. 4 (50 runs) -- ~2-4h
  4. Exp. 5 (50 runs) -- ~2-4h
  5. Exp. 2 (300 runs) -- ~12-24h (le plus long, en dernier)
- **Risque** : ELEVE -- rate limits APIs, modeles locaux qui plantent

---

### Phase 9 : Analyse et rapport (Semaine 8-10)

#### 9.1 Analyse de chaque experience
- Agreger metriques, Bootstrap CI, visualisations, sauvegarder dans `data/results/`.

#### 9.2 Tests d'hypotheses
- **H1** : Mann-Whitney U entre DTW(Exp.1) et DTW(Exp.3). p < 0.05 ?
- **H2** : Taux de basculement Exp.4. >= 90% coupable ?
- **H3** : Spearman moyen Exp.1. > 0.6 ?
- **H4** : tipping_point(Exp.1) vs tipping_point(Exp.5). Mann-Whitney.
- **H5** : DTW(Exp.2) vs DTW(Exp.3). Test de permutation.
- **H6** : Capitulation score moyen Exp.1 pour Jure 3. > 3 ?

#### 9.3 Evaluation qualitative (echantillon)
- Sur 10 runs de Exp.1 : LLM-as-judge (~1200 evaluations), detection arguments, capitulation.
- Cout estime : ~10-25 EUR.

#### 9.4 Redaction du rapport
- Structure : Ch.1-7 + Annexes (cf. cahier des charges).

---

## Strategie de test

### Tests unitaires (couverture cible : 85%+)

| Fichier de test | Module teste | Points cles |
|-----------------|--------------|-------------|
| `test_message.py` | `core/message.py` | Immutabilite, serialisation, enum Vote |
| `test_schemas.py` | `storage/schemas.py` | Frozen dataclasses, validation |
| `test_transcript.py` | `core/transcript.py` | Add retourne nouveau transcript, buffer glissant |
| `test_vote_manager.py` | `jury/vote_manager.py` | Public vs secret, unanimite, comptage |
| `test_debate_protocol.py` | `jury/debate_protocol.py` | Ordre de parole, frequence vote, terminaison |
| `test_dtw.py` | `analytics/dtw.py` | Trajectoire identique=0, symetrie, triangle |
| `test_spearman.py` | `analytics/spearman.py` | Ordre identique=1.0, inverse=-1.0 |
| `test_frobenius.py` | `analytics/frobenius.py` | Matrices identiques=0, connues |
| `test_influence_matrix.py` | `analytics/influence_matrix.py` | Extraction sur donnees synthetiques |
| `test_tipping_point.py` | `analytics/tipping_point.py` | Cas limites (jamais, tour 1, dernier tour) |
| `test_bootstrap.py` | `analytics/bootstrap.py` | CI contient la moyenne, largeur correcte |
| `test_mann_whitney.py` | `analytics/mann_whitney.py` | Distributions identiques/differentes |
| `test_personality_coherence.py` | `evaluation/personality_coherence.py` | Vecteurs identiques=1.0, orthogonaux=0 |
| `test_run_recorder.py` | `storage/run_recorder.py` | Ecriture, lecture, resume, idempotence |

### Tests d'integration (`@pytest.mark.integration`)

| Fichier de test | Flux teste | Prerequis |
|-----------------|------------|-----------|
| `test_router_litellm.py` | 1 appel reel a Gemini Flash | API key Google |
| `test_orchestrator_single_round.py` | 1 tour avec 3 agents mock | Aucun |
| `test_experiment_e2e.py` | 1 run complet avec agents mock | Aucun |
| `test_llm_judge.py` | 1 evaluation avec Claude Haiku | API key Anthropic |

### Test E2E

| Fichier de test | Flux teste | Prerequis |
|-----------------|------------|-----------|
| `test_full_debate.py` | 1 run complet reel (12 agents) | Toutes API keys + modeles locaux |

---

## Risques et mitigations

### R1 -- Parsing des votes (CRITIQUE)
- **Risque** : Les modeles locaux (surtout Phi-3 3.8B) peuvent ne pas respecter le format JSON.
- **Mitigation** : Triple parsing (JSON -> regex -> LLM de correction). Si tout echoue, le jure garde son vote precedent. Si >20% des votes echouent, le run est marque invalide.

### R2 -- Fenetre de contexte des petits modeles (ELEVE)
- **Risque** : Phi-3 Mini (4096 tokens) deborde apres 10 tours.
- **Mitigation** : Buffer glissant (DA6) -- 3-5 derniers messages in extenso, reste resume par Mistral Nemo.

### R3 -- Disponibilite des GPUs universitaires (ELEVE)
- **Risque** : 2x 48 Go VRAM pas toujours disponibles.
- **Mitigation** : (a) Dev/test avec Ollama local (Phi-3 + Mistral Nemo). (b) Reservation de slots GPU. (c) Execution sequentielle si 1 seul GPU.

### R4 -- Cout des APIs depassant le budget (MOYEN)
- **Risque** : ~81 000 appels API, si prompts trop longs le cout explose.
- **Mitigation** : Monitoring cout temps reel, seuil d'alerte a 80%, reduire a 30 runs si necessaire, Gemini Flash comme fallback quasi-gratuit.

### R5 -- Le Jure 8 (GPT-5 Mini) cede trop vite (ELEVE)
- **Risque** : LLMs tendent a etre accommodants sous pression de conformite.
- **Mitigation** : Prompt fortement directif, injection de conviction elevee, tester avec Mistral Large si probleme persiste.

### R6 -- Unanimite trop rapide ou jamais atteinte (MOYEN)
- **Mitigation** : Max 20 tours, run sans unanimite valide, ajuster frequence des votes.

### R7 -- Les LLMs connaissent le film (CRITIQUE)
- **Risque** : Reproduction par memorisation plutot que simulation emergente.
- **Mitigation** : (a) Ne JAMAIS mentionner "12 Angry Men" dans les prompts. (b) Preuves reformulees. (c) Exp. 2 et 4 comme controle (si le comportement change, pas de memorisation).

### R8 -- Coherence inter-runs (MOYEN)
- **Mitigation** : Bootstrap CI, augmenter les runs si CI trop larges, temperature fixee a 0.7.

---

## Dependances externes

| Dependance | Version | Usage | Risque |
|------------|---------|-------|--------|
| `litellm` | >= 1.40 | Routage multi-LLM | Faible |
| `pydantic` | >= 2.0 | Validation, settings | Faible |
| `numpy` | >= 1.24 | Calculs numeriques | Faible |
| `scipy` | >= 1.10 | Spearman, Mann-Whitney | Faible |
| `networkx` | >= 3.0 | Graphe d'influence | Faible |
| `matplotlib` | >= 3.7 | Visualisation | Faible |
| `seaborn` | >= 0.12 | Heatmaps | Faible |
| `pytest` | >= 7.0 | Tests | Faible |
| `pytest-asyncio` | >= 0.21 | Tests async | Faible |
| `dtaidistance` | >= 2.3 | DTW | Faible |
| `sentence-transformers` | >= 2.0 | Embeddings coherence | Moyen |
| `rich` ou `tqdm` | latest | Barre de progression | Faible |

---

## Calendrier detaille (10 semaines)

| Semaine | Phase | Livrables | Critere de validation |
|---------|-------|-----------|----------------------|
| 1 | Phase 1 + 2 (debut) | Modeles de donnees, config, ground truth, debut prompts | Tests unitaires passent, ground truth encode |
| 2 | Phase 2 (fin) + 3 (debut) | 12 system prompts, contexte du proces, debut orchestrateur | Validation des prompts via script |
| 3 | Phase 3 (fin) + 4 (debut) | Orchestrateur complet, router, experiences configurees | 1 tour de debat fonctionne (3 agents mock) |
| 4 | Phase 4 (fin) + 5 (debut) | Toutes les experiences, persistance, debut analytique | 1 run complet end-to-end |
| 5 | Phase 5 (fin) + 6 (debut) + 8.1-8.3 | Metriques completes, debut evaluation, dry run reel | Dry run avec 12 vrais agents |
| 6 | Phase 6 (fin) + 7 + 8.3 | Evaluation complete, visualisation, calibration prompts | Graphes generes sur dry run |
| 7 | Phase 8.4 | Runs Exp. 1 (50), Exp. 3 (50), Exp. 4 (50) | 150 runs completes, premieres analyses |
| 8 | Phase 8.4 (suite) | Runs Exp. 5 (50), Exp. 2 (300) | 450 runs completes |
| 9 | Phase 9 | Analyse complete, tests d'hypotheses, evaluation qualitative | Toutes hypotheses testees, visualisations |
| 10 | Phase 9 (fin) | Redaction rapport, preparation soutenance | Rapport complet, annexes |

---

## Criteres de succes

- [ ] Les 12 agents repondent de maniere coherente avec leur personnalite (role adherence moyen > 3.5/5)
- [ ] Au moins 450 runs completes et enregistrees en JSONL
- [ ] DTW moyen Exp. 1 < DTW moyen Exp. 3 (H1)
- [ ] Taux de verdict coupable Exp. 4 > 90% (H2)
- [ ] Spearman moyen > 0.6 pour Exp. 1 (H3)
- [ ] Au moins 60% des arguments pivots decouverts
- [ ] Budget total < 125 EUR
- [ ] Couverture de tests >= 80%
- [ ] Code reutilisable par le Projet 1 (modules `core/` et `analytics/` sans dependance a `jury/`)
- [ ] Rapport final complet avec visualisations et tests statistiques

---

## Fichiers cles -- chemin critique

1. `src/core/config.py` -- sans configuration, rien ne fonctionne
2. `src/core/message.py` + `src/storage/schemas.py` -- modeles de donnees fondamentaux
3. `src/jury/trial_evidence.md` -- contexte du proces
4. `src/jury/prompts/juror_08_dissident.md` -- le prompt le plus critique (Jure 8)
5. `src/core/router.py` -- routage LLM
6. `src/core/agent.py` + `src/jury/juror.py` -- agents
7. `src/core/orchestrator.py` -- boucle de debat
8. `src/jury/vote_manager.py` -- votes
9. `src/storage/run_recorder.py` -- persistance
10. `src/analytics/dtw.py` + `src/analytics/spearman.py` -- metriques principales

---

Ce plan couvre la totalite du projet. Chaque phase est livrable independamment et testable incrementalement. Le chemin critique passe par les phases 1-4 (prerequis pour les runs) puis la phase 8 (execution). Les phases 5-7 (analytique, evaluation, visualisation) peuvent etre developpees en parallele des premieres experiences.
