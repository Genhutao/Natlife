"""Local N1 chat. The clock supplies ticks. The model chooses the next action or quiet."""

import argparse
import asyncio
import pickle
import time
from contextlib import asynccontextmanager, suppress
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import ClassVar, Literal

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .concept_train import ROOT, tokenizer, tokens
from .live_activity import pending_plan, traced
from .neural_dialogue import Conversation, NeuralDialogue
from .online_correction import OPTIONS
from .timeline import symbols

HOST = "127.0.0.1"
PORT = 18087
TTL = 1800
CAPACITY = 12


class Event(BaseModel):
    extended: ClassVar[bool] = False
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    action: Literal[
        "say",
        "advance",
        "reset",
        "auto",
        "tick",
        "feedback",
        "undo",
        "exercise",
        "stop",
        "calibrate",
        "journal",
        "discard_log",
        "attention",
        "profile",
        "forget_profile",
    ]
    text: str = Field(default="", max_length=94)
    days: int = Field(default=0, ge=0, le=365)
    enabled: bool | None = None
    handle: str = Field(default="", max_length=43)
    intent: str = ""
    exercise: str = ""
    calibration: dict[str, list[float | int]] | None = Field(default=None, max_length=8)
    turn: int = Field(default=0, ge=0)
    intensity: Literal["off", "low", "normal", "deep", "auto"] | None = None

    @model_validator(mode="after")
    def check(self):
        if bool(self.text) != (self.action == "say") or (self.action == "advance") != bool(self.days):
            raise ValueError("input does not match action")
        if (self.intensity is not None) != (self.action == "attention"):
            raise ValueError("attention level missing or unexpected")
        if self.handle and (self.action != "profile" or not self.enabled):
            raise ValueError("unexpected profile")
        if (self.enabled is not None) != (self.action in ("auto", "journal", "profile")):
            raise ValueError("auto setting missing or unexpected")
        if (self.action == "exercise") != bool(self.exercise):
            raise ValueError("exercise id missing or unexpected")
        if (self.action == "calibrate") != (self.calibration is not None):
            raise ValueError("calibration missing or unexpected")
        if self.action == "feedback":
            if self.intent not in OPTIONS:
                raise ValueError("unknown intent")
        elif self.intent:
            raise ValueError("feedback not expected")
        if (self.action in ("feedback", "undo")) != bool(self.turn):
            raise ValueError("invalid feedback turn")
        if not self.extended and len(list(symbols(self.text))) > 94:
            raise ValueError("too many symbols")
        return self


class ScopedEvent(Event):
    extended: ClassVar[bool] = True
    text: str = Field(default="", max_length=384)


def infer(c, text, day, *, idea=None, defer_occasion=False, flow=None, allow_speech=False):
    try:
        started = time.perf_counter_ns()
        branch = c.branch()
        if hasattr(branch, "defer_occasion"):
            branch.defer_occasion = defer_occasion
        if flow is not None:
            branch.live_flow = flow
            branch.allow_speech = allow_speech
        result = branch.step(text, day, idea=idea) if idea else branch.step(text, day)
        if flow is not None:
            branch.live_flow = None
        if hasattr(c, "system"):
            from .deliberation import explain

            explain(c, branch, text, day, result, started)
        return branch, result
    finally:
        tokens.cache_clear()
        tokenizer()._chunk_cache.clear()


def create_app(
    port=PORT,
    version="n1_resonance",
    delay=18.0,
    next_delay=9.0,
    associative=False,
    proactive=False,
    turn_taking=False,
    floor_name="n1_dialogic",
    facts=None,
    theatre=None,
    afterthought=False,
    stance=None,
    policy="n1_mind",
    reflection=False,
    chronology=False,
    scope=False,
    journal=False,
    journal_folder=None,
    growth=False,
    profiles=False,
    profile_folder=None,
    topic="n1_predicate",
    attribution=False,
    citation=False,
    citation_name="n1_citation",
    verbatim=None,
    affective=None,
    self_view=None,
    cast_view=None,
    retention=None,
    imprint=None,
    reader=None,
    attention=None,
    frames=None,
    claims=None,
    places=None,
    place_view="n1_place_view",
    situational=None,
    outcomes=None,
    resumption=None,
    quantities=None,
    motives=None,
    motive_policy=None,
    reinstatement=None,
    autonomy=None,
    reverie="n1_reverie_trace",
    practical=False,
    practical_v2=False,
    occasions=False,
    interaction=False,
    choices=False,
    reference=False,
    moments=False,
    word_use=False,
    exchange=False,
    gesture=False,
    contrast=False,
    adjustment=False,
    reception=False,
    sharing=False,
    role_follow=False,
    role_description=None,
    day_memory=None,
    episode_graph=False,
    utterance_scope=None,
    turn_link=None,
    voice_return=None,
    listening=None,
    referent_share=None,
    trace_context=None,
    grounded_voice=None,
    basis_reader=None,
    affect_follow=None,
    episode_reader=None,
    stage_view=None,
    program_sketch=None,
    speech_variation=False,
    food_span=None,
):
    if stage_view and not (role_description and role_description.startswith("n1_role_focus_")
                           and referent_share and sharing and theatre):
        raise ValueError("scene perspective requires a role focus and a shared, attributed scene")
    if affect_follow and not (affective and reception and turn_link and verbatim):
        raise ValueError("affect follow-up needs temporal affect, reception, last speech and tape")
    if episode_reader and not episode_graph:
        raise ValueError("a transition reader needs the episode graph")
    if grounded_voice and not proactive:
        raise ValueError("grounded voice needs the active dialogue model")
    if program_sketch and not proactive:
        raise ValueError("program sketch needs the active dialogue model")
    if food_span and not stage_view:
        raise ValueError("food span requires the scene-view reader")
    if basis_reader and not (grounded_voice and (occasions or places)):
        raise ValueError("basis questions require a voice and an evidence reader")
    if trace_context and (not occasions or not trace_context.startswith("n1_trace_context_")
                          or not trace_context.removeprefix("n1_trace_context_").isalnum()):
        raise ValueError("trace context needs an episode bank and a trained context reader")
    if reception and not (adjustment and (affective or "").startswith("n1_affective_temporal")):
        raise ValueError("reception requires adjustment and temporal affect")
    if listening and (not utterance_scope or not voice_return or
                      not listening.startswith("n1_listen_") or not listening[10:].isalnum()):
        raise ValueError("listening requires scoped input, a learned floor and a valid checkpoint")
    if voice_return and (not turn_taking or floor_name != "n1_voice_coupled" or resumption != "n1_resumption_boundaries"):
        raise ValueError("voice return requires coupled timing and learned resumption")
    if referent_share and not sharing:
        raise ValueError("referent sharing requires the sharing model")
    if turn_link and not (sharing and autonomy):
        raise ValueError('turn linkage needs speech delivery and focus')
    if utterance_scope and not (day_memory and proactive):
        raise ValueError("scope decoding requires an active day language model")
    if episode_graph and not proactive:
        raise ValueError("episode graph requires proactive mode")
    if day_memory and not (growth and proactive):
        raise ValueError("day memory requires growth and proactive mode")
    if role_description and not (reference and theatre):
        raise ValueError("descriptive roles require reference and theatre")
    if role_follow and not (sharing and autonomy):
        raise ValueError("role follow requires sharing and autonomy")
    if sharing and not (word_use and growth):
        raise ValueError("sharing requires word_use and growth")
    if adjustment and not word_use:
        raise ValueError("adjustment requires word_use")
    if contrast and not gesture:
        raise ValueError("contrast requires gesture")
    if gesture and not exchange:
        raise ValueError("gesture requires exchange")
    if exchange and not word_use:
        raise ValueError("exchange requires word_use")
    if word_use and not moments:
        raise ValueError("word_use requires moments")
    if moments and not reference:
        raise ValueError("moments requires reference")
    if reference and not choices:
        raise ValueError("reference requires choices")
    if choices and not (quantities and autonomy):
        raise ValueError("choices requires autonomous tasks")
    stance_model = "n1_response_position" if choices else "n1_response_attitude_tone"
    purpose_model = "n1_joint_direction" if choices else "n1_joint_identity"
    joint_model = "n1_joint_voice_direction" if choices else "n1_joint_voice"
    expression_model = "n1_expression_consistent" if choices else "n1_expression_ellipsis"
    if reference:
        purpose_model = "n1_joint_register"
        stance_model = "n1_response_stage"
        joint_model = "n1_joint_voice_witness"
    if interaction and not (quantities and autonomy):
        raise ValueError("interaction learning requires autonomous tasks")
    if autonomy and not (attention and proactive and reverie):
        raise ValueError("autonomy requires attention, initiative and a composer")
    if (quantities or motives or claims or places or situational) and not proactive:
        raise ValueError("additional event encoders require the initiative system")
    if motive_policy and not motives:
        raise ValueError("specify a role goal reader for this policy")
    if frames and not proactive:
        raise ValueError("speaker frames require the initiative system")
    if resumption and not turn_taking:
        raise ValueError("resume encoder needs active turn taking")
    if reinstatement and not attention:
        raise ValueError("recall requires ongoing attention")
    if (practical or practical_v2 or occasions) and not proactive:
        raise ValueError("additional readers require initiative")
    if practical and practical_v2:
        raise ValueError("choose one practical reader")
    if outcomes and not growth:
        raise ValueError("personal outcome weights require concept projections")
    if attention and not growth:
        raise ValueError("ongoing attention needs a concept model")
    if imprint and not retention:
        raise ValueError("incremental updates require retention")
    if reader and not growth:
        raise ValueError("a concept reader requires growth")
    if retention and not growth:
        raise ValueError("durable concepts require growth")
    if cast_view and theatre != "n1_recipient":
        raise ValueError("joint cast perception requires recipient theatre")
    if self_view and not (affective or "").startswith("n1_affective_temporal"):
        raise ValueError("social speaker tracking requires temporal affect")
    if affective and not (proactive and stance):
        raise ValueError("affective memory requires initiative and stance")
    if verbatim and not proactive:
        raise ValueError("verbatim requires the initiative system")
    attribution = attribution or citation
    if attribution and not growth:
        raise ValueError("attribution requires growth")
    if profiles and not growth:
        raise ValueError("profiles require growth")
    if growth and not proactive:
        raise ValueError("learned focus needs the initiative system")
    if afterthought and theatre not in (
        "n1_viewpoint",
        "n1_nuance",
        "n1_discourse",
        "n1_shared",
        "n1_recipient",
    ):
        raise ValueError("afterthought requires learned cast memory")
    if (chronology or scope) and not reflection:
        raise ValueError("chronology requires reflection")
    if reflection and not stance:
        raise ValueError("reflection requires a stance model")
    if (turn_taking or facts or theatre or stance) and not proactive:
        raise ValueError("turn-taking, fact reading and theatre require proactive dialogue")
    authority = f"{HOST}:{port}"

    @asynccontextmanager
    async def lifespan(app):
        extras = dict(associative=True) if associative else {}
        if policy != "n1_mind":
            extras["policy"] = policy
        app.state.network = NeuralDialogue.load(version, **extras)
        if proactive:
            from .initiative_runtime import InitiativeSystem

            app.state.network = InitiativeSystem.load(app.state.network, devices=True)
            if food_span:
                from .stage_food_span import Reader as FoodReader

                app.state.network.food_span = FoodReader.load(food_span)
            if program_sketch:
                from .program_sketch_session import Programming

                app.state.network.program_sketch = Programming.load(program_sketch)
            if grounded_voice:
                from .grounded_voice import Voice as GroundedVoice

                app.state.network.grounded_voice = GroundedVoice.load(grounded_voice)
            if basis_reader:
                from .citation import Citation

                app.state.network.basis_reader = Citation.load(basis_reader)
            if affect_follow:
                from .affect_follow import Reader as AffectFollow

                app.state.network.affect_follow = AffectFollow.load(affect_follow)
            if stage_view:
                from .stage_view import Reader as StageReader

                app.state.network.stage_view = StageReader.load(stage_view)
            if episode_graph:
                from .episode_graph import EpisodeGraph

                if episode_reader:
                    from .episode_transition_load import load as load_graph

                    app.state.network.episode_graph = load_graph(episode_reader)
                else:
                    app.state.network.episode_graph = EpisodeGraph.load()
            if day_memory:
                from .day_memory import DayMemory
                from .day_voice import Resonance

                app.state.network.day_reader = DayMemory.trained(day_memory, Resonance.load("v2"))
            if utterance_scope:
                from .scoped_turn import load_scope

                app.state.network.utterance_scope = load_scope(utterance_scope)
                if listening:
                    from .listening_attending import load as load_listener

                    app.state.network.listening = load_listener(listening)
            if turn_taking:
                from .turntaking import load_floor

                app.state.network.floor = load_floor(floor_name)
                if resumption:
                    alternate = load_floor(resumption)
                    standard = app.state.network.floor
                    if (
                        standard.cues != alternate.cues
                        or standard.actions != alternate.actions
                        or any(
                            not torch.equal(v, alternate.state_dict()[k])
                            for k, v in standard.state_dict().items()
                            if not k.startswith("encoder.")
                        )
                    ):
                        raise ValueError("resumption GRU differs from the active floor model")
                    app.state.network.resumption = alternate
                if voice_return:
                    from .voice_return import VoiceReturn

                    app.state.network.voice_return = VoiceReturn.load(voice_return)
            if places:
                if place_view.startswith("n1_place_survey"):
                    from .place_alignment import AlignedSurvey as PlaceReader
                else:
                    from .place_runtime import Places as PlaceReader

                from .place_dialogue import CompoundPlaces

                app.state.network.places = CompoundPlaces(PlaceReader.load(places, place_view))
            if situational:
                from .place_voice import PlaceVoice
                from .situational import Situational

                app.state.network.situational = Situational.load(situational)
                app.state.network.situation_voice = (
                    app.state.network.places.voice
                    if places
                    else PlaceVoice.load("n1_claims_voice_place")
                )
            if claims:
                from .claims_runtime import Claims

                app.state.network.claims = Claims.load(claims)
            if frames:
                from .participant_frame import Frames

                app.state.network.frames = Frames.load(frames)
            if quantities:
                from .quantity_runtime import Quantities

                app.state.network.quantities = Quantities.load(quantities)
                if autonomy:
                    from .request_session import Tasks

                    app.state.network.tasks = Tasks.load(
                        app.state.network.quantities.machine,
                        reader=expression_model,
                        editor=components.get("editor"),
                        attitude=stance_model,
                        followup="n1_response_clarify" if choices else None,
                    )
                    if interaction:
                        from .interaction_session import Feedback

                        app.state.network.interaction = Feedback.load()
            if practical or practical_v2:
                from .practical_model import WEIGHTS, WEIGHTS_V2, Practical

                app.state.network.practical = Practical.load(WEIGHTS_V2 if practical_v2 else WEIGHTS)
            if occasions:
                from .occasion_link import load as load_episodes

                app.state.network.occasions = load_episodes(capacity=72, verify=True)
                if trace_context:
                    from .trace_context import TraceBank

                    app.state.network.occasions = TraceBank.from_bank(
                        app.state.network.occasions, reader=trace_context
                    )
            if motives:
                if motives.startswith("role_continuity_"):
                    from .role_continuity import Continuity as Motives
                else:
                    from .role_goal_runtime import Motives

                app.state.network.motives = Motives.load(motives, motive_policy or "n1_role_goal_policy")
            if theatre:
                from .theatre_model import Theatre

                app.state.network.theatre = Theatre.load(theatre)
                if cast_view:
                    from .viewpoint import PointOfView

                    app.state.network.theatre.perspective = PointOfView.load(cast_view)
                if afterthought:
                    from .afterthought import Continuation

                    app.state.network.continuation = Continuation.load(
                        app.state.network.theatre.memory.binding
                    )
            if stance:
                from .stance import Empathy

                app.state.network.stance = Empathy.load(stance)
            if reflection:
                from .reflection import Reflection

                app.state.network.reflection = Reflection.load(chronology=chronology, scope=scope)
            if growth:
                from .growth_session import Learning

                app.state.network.learning = Learning.load(language=components["language"], topic=topic)
                if outcomes:
                    from .outcome_runtime import Outcomes

                    app.state.network.outcomes = Outcomes.load(
                        outcomes, app.state.network.learning.graph
                    )
                if reinstatement:
                    app.state.network.learning.enable_recall(reinstatement)
                if retention:
                    from .durability import Durability

                    app.state.network.learning.graph.retention = Durability.load(retention)
                    if imprint:
                        from .imprint import Imprint

                        app.state.network.learning.graph.imprint = Imprint.load(imprint)
                if reader:
                    from .growth_language import GrowthEncoder

                    # The graph retains its own immutable profile vocabulary.
                    app.state.network.learning.reader = GrowthEncoder.load(reader)
                if attribution:
                    from .attribution import Attributor

                    if citation:
                        from .citation import Citation

                        app.state.network.learning.attribution = Citation.load(components["attribution"])
                    else:
                        app.state.network.learning.attribution = Attributor.load(
                            components["attribution"]
                        )
            if affective:
                if affective.startswith("n1_affective_temporal"):
                    from .affective_temporal import TemporalAffect

                    app.state.network.affective = TemporalAffect.load(affective)
                    if reception:
                        from .affective_reception import Reception
                        from .reception_appraisal import Appraisal
                        from .reception_source import SourceReader

                        net = app.state.network
                        net.reception = SourceReader.trained(net.affective, components["reception"])
                        net.reception.previous = Reception.trained(
                            net.affective, components["reception_prior"]
                        )
                        net.affective.base = net.reception
                        net.appraisal = Appraisal.load(components["appraisal"])
                else:
                    from .affective_memory import AffectiveMemory

                    app.state.network.affective = AffectiveMemory.load(affective)
            if self_view:
                from .social_subject import SelfView

                app.state.network.self_view = SelfView.load(app.state.network.affective, self_view)
            if verbatim:
                from .verbatim import Verbatim

                if verbatim.startswith("n1_exact"):
                    from .verbatim_scope import ExactReader

                    app.state.network.verbatim = ExactReader.load(verbatim)
                else:
                    app.state.network.verbatim = Verbatim.load(verbatim)
            if facts:
                from .reader import load_reader

                app.state.network.reader = load_reader(facts)
        if attention:
            from .attention_budget import AttentionBudget

            app.state.attention = AttentionBudget.load(attention)
        app.state.tempo = app.state.composer = None
        if autonomy:
            from .mental_pace import Tempo
            from .reverie import Reverie

            app.state.tempo = Tempo.load(autonomy)
            app.state.composer = Reverie.load(reverie)
            from .action_cue import ActionCue
            from .action_voice import ActionVoice
            from .concern_context import Continuity
            from .contact import Contact
            from .impulse import Impulse
            from .impulse_link import LinkVoice
            from .impulse_novelty import Novelty
            from .impulse_voice import Voice
            from .invite_voice import Tell
            from .resonance import Resonance

            app.state.network.impulse = Impulse.load()
            app.state.network.action_cue = ActionCue.load("n1_action_direction")
            app.state.network.action_voice = ActionVoice.load()
            from .gist import Gist
            from .joint_turn import JointTurn
            from .joint_voice import JointVoice
            from .purpose_voice import Voice as PurposeVoice

            app.state.network.purpose = JointTurn.load(purpose_model)
            if reference:
                from .relationship import RelationNet
                from .role_entry import RoleEntry

                if moments:
                    from .imitation import Imitation
                    from .imitation_session import Voice as ImitationVoice
                    from .moment import Moment
                    from .moment_voice import MomentVoice

                    app.state.network.imitation = Imitation.load(components["imitation"])
                    app.state.network.imitation_voice = ImitationVoice.load(
                        components["imitation_voice"]
                    )
                    if word_use:
                        from .word_axis import Axis
                        from .word_episode import Episode
                        from .word_episode import Voice as EpisodeVoice
                        from .word_focus import Focus as Words
                        from .word_focus import Speech as WordVoice

                        app.state.network.word_use = Words.load(components["word_use"])
                        if turn_link:
                            from .turn_link import Listener

                            app.state.network.turn_link = Listener.load(components["turn_link"])
                        if role_follow:
                            from .role_follow import Follow

                            app.state.network.role_follow = Follow.load(components["role_follow"])
                        if sharing:
                            from .word_inquiry import Inquiry
                            from .word_sharing_binding import load as load_sharing

                            app.state.network.inquiry = Inquiry.load(components["inquiry"])
                            app.state.network.inquiry.addresses = Inquiry.load(components["addresses"])
                            app.state.network.sharing = load_sharing(
                                components["sharing"], components["sharing_earlier"]
                            )
                            if referent_share:
                                from .referent_share import Reader as ShareReader

                                app.state.network.referent_share = ShareReader.load(referent_share)
                        if adjustment:
                            from .word_adjustment_session import load as load_adjustment

                            app.state.network.adjustment = load_adjustment(components["adjustment"])
                        app.state.network.word_voice = WordVoice.load(components["word_use"])
                        app.state.network.episode = Episode.load(components["episode"])
                        app.state.network.episode_axis = Axis.load(components["episode_axis"])
                        app.state.network.episode_voice = EpisodeVoice.load(components["episode"])
                        if exchange:
                            from .word_acting import Actor
                            from .word_exchange import Exchange
                            from .word_phonation import Reader as ExchangeReader
                            from .word_sound_units import Units

                            app.state.network.exchange = ExchangeReader(
                                Exchange.load(components["exchange"]), Units.load(components["phonation"])
                            )
                            app.state.network.acting = Actor.load(components["acting"])
                            if gesture:
                                if contrast:
                                    from .word_contrast import (
                                        Contrast as InteractionModel,
                                    )
                                else:
                                    from .word_gesture import (
                                        Gesture as InteractionModel,
                                    )

                                app.state.network.gesture = InteractionModel.load(components["gesture"])
                    app.state.network.moment = Moment.load(components["moment"])
                    app.state.network.moment_voice = MomentVoice.load(components["moment_voice"])
                if role_description:
                    if role_description.startswith("n1_role_focus_"):
                        from .role_focus import RoleFocus as SceneReader
                    else:
                        from .role_description import RoleDescription as SceneReader

                    app.state.network.role_entry = SceneReader.load(components["role_entry"])
                else:
                    app.state.network.role_entry = RoleEntry.load(components["role_entry"])

                app.state.network.relationships = RelationNet.load(components["relationships"])
            app.state.network.gist = Gist.load()
            app.state.network.joint_voice = JointVoice.load(joint_model)
            app.state.network.purpose_voice = PurposeVoice.load()
            app.state.network.invitation = Contact.load("n1_contact_transfer_roles")
            app.state.network.continuity = Continuity.load()
            app.state.network.invite_voice = Tell.load()
            app.state.network.novelty = Novelty.load()
            app.state.network.resonance = Resonance.load()
            app.state.network.link_voice = LinkVoice.load()
            app.state.network.impulse_voice = Voice.load()
            app.state.network.impulse_composer = app.state.composer
        app.state.lock = asyncio.Lock()
        app.state.connections = 0
        from .chat_journal import HOME, Journal

        app.state.journal = Journal(journal_folder or HOME) if journal else None
        app.state.profiles = None
        if profiles:
            from .profile_store import HOME as PROFILE_HOME
            from .profile_store import Profiles, signature

            app.state.profiles = Profiles(profile_folder or PROFILE_HOME, signature(components))
        app.state.ambient = None
        worker = None
        try:
            if autonomy:
                from .attention_stream import Stream

                async def private_activity(event, epoch):
                    # There is neither an outbox nor a recipient for this stream.
                    if event["kind"] == "error":
                        app.state.ambient.errors += 1

                ambient = Stream(
                    app.state.attention,
                    app.state.network,
                    private_activity,
                    tempo=app.state.tempo,
                    composer=app.state.composer,
                )
                ambient.allow_speech = False
                ambient.errors = 0
                ambient.reset(conversation(), date.today())
                app.state.ambient = ambient
                worker = asyncio.create_task(ambient.run())
            yield
        finally:
            if worker is not None:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
                app.state.ambient = None
            if app.state.journal is not None:
                app.state.journal.close()
            if app.state.profiles is not None:
                app.state.profiles.close()
            app.state.network = None

    app = FastAPI(lifespan=lifespan, docs_url=None, openapi_url=None, redoc_url=None)

    from .chat_review import attach

    components = dict(
        version=version,
        associative=associative,
        proactive=proactive,
        floor=floor_name if turn_taking else None,
        reader=facts,
        theatre=theatre,
        afterthought=afterthought,
        stance=stance,
        policy=policy,
        reflection=reflection,
        chronology=chronology,
        scope=scope,
    )
    if growth:
        components.update(
            topic=topic,
            language="n1_sprout_clues" if topic == "n1_discourse_depth" else "n1_sprout",
            cursor="n1_conflicts",
            experience="n1_plastic",
            policy_focus="n1_exchange_depth"
            if topic == "n1_discourse_depth"
            else "n1_exchange_form"
            if topic == "n1_meaning"
            else "n1_factorial"
            if topic == "n1_redirect"
            else "n1_purpose_form"
            if topic == "n1_framing"
            else "n1_focus_dialogue",
            branches="n1_spread"
            if topic in ("n1_redirect", "n1_meaning", "n1_discourse_depth")
            else None,
        )
    if utterance_scope:
        components.update(utterance_scope=utterance_scope)
    if episode_graph:
        components.update(episode_graph=episode_reader or "episode_graph_v1")
    if day_memory:
        components.update(day_memory="pattern_" + day_memory, day_gate="pattern_gate_d1",
                          day_adapter="studio224", day_voice="day_voice_v2")
    if retention:
        components["retention"] = retention
    if imprint:
        components["imprint"] = imprint
    if reader:
        components["concept_reader"] = reader
    if attention:
        components["attention"] = attention
    if autonomy:
        components.update(
            autonomy=autonomy,
            reverie=reverie,
            impulse="n1_impulse",
            impulse_voice="n1_impulse_voice",
            novelty="n1_impulse_novelty",
            resonance="n1_impulse_attention",
            link_voice="n1_impulse_link",
            invitation="n1_contact_transfer_roles",
            action_cue="n1_action_direction",
            action_voice="n1_action_voice",
            purpose=purpose_model,
            gist="n1_gist",
            joint_voice=joint_model,
            purpose_voice="n1_purpose_voice",
            continuity="n1_social_return",
            invite_voice="n1_invite_contact",
        )
    if reinstatement:
        components.update(reinstatement=reinstatement, agenda="n1_focus_dialogue")
    if places:
        components.update(
            places=places,
            view=place_view,
            source_role="n1_evidence_role",
            commitments="n1_commitments",
        )
    if situational:
        components["situational"] = situational
    if practical or practical_v2:
        components["practical"] = "n1_practical_v2" if practical_v2 else "n1_practical"
    if occasions:
        from .occasion_link import NAMES as occasion_models
        from .occasion_verify import NAME as verify_name

        components.update(
            **occasion_models,
            occasion_verify=verify_name,
            refocus="n1_refocus",
            checked="n1_refocus_checked",
            occasion_retention="n1_durability",
            occasion_imprint="n1_incremental",
        )
        if trace_context:
            components["trace_context"] = trace_context
    if outcomes:
        components.update(
            outcomes=outcomes, utility="n1_outcome_update_trace", outcome_voice="n1_outcome_voice"
        )
    if places or situational:
        components["place_voice"] = "n1_claims_voice_place"
    if claims:
        components.update(claims=claims, commitments="n1_commitments", claim_voice="n1_claims_voice")
    if frames:
        components["frames"] = frames
    if word_use:
        components["word_use"] = "n1_word_carry"
        if sharing:
            components["inquiry"] = "n1_word_inquiry_transfer"
            components["addresses"] = "n1_word_inquiry_addresses"
            if turn_link:
                components["turn_link"] = turn_link
            if role_follow:
                components["role_follow"] = "n1_role_follow"
            components["sharing"] = "n1_word_sharing_commit"
            components["sharing_earlier"] = "n1_word_sharing_context"
        if adjustment:
            components["adjustment"] = "n1_word_adjustment_roles_context"
            if reception:
                components["reception"] = "n1_affective_reception_questions"
                components["reception_prior"] = "n1_affective_reception"
                components["appraisal"] = "n1_reception_appraisal_interactions"
        components["episode"] = "n1_word_episode_subject"
        components["episode_axis"] = "n1_word_axis"
        if exchange:
            components.update(exchange="n1_word_exchange", phonation="n1_word_sound_units", acting="n1_word_acting")
            if gesture:
                components["gesture"] = "n1_word_contrast_request" if contrast else "n1_word_gesture_v3"
    if moments:
        components.update(
            moment="n1_moment_scope",
            moment_voice="n1_moment_voice_path",
            imitation="n1_imitation_scope",
            imitation_voice="n1_imitation_voice",
        )
    if reference:
        components.update(
            relationships="n1_relationship_appraisal" if moments else "n1_relationship_activity",
            editor="n1_expression_edit_context",
            role_entry=role_description or "n1_role_entry_intent",
        )
    if quantities:
        components["quantities"] = quantities
        if autonomy:
            components.update(
                expression=expression_model,
                response_attitude=stance_model,
                **({"followup_attitude": "n1_response_clarify"} if choices else {}),
                willingness="n1_willingness_carry",
                request_voice="n1_request_voice",
            )
    if interaction:
        from .interaction_session import READER

        components.update(
            interaction="n1_interaction_synapses",
            influence="n1_interaction_influence",
            evaluation=READER,
            feedback_voice="n1_interaction_voice",
        )
    if motives:
        components["motives"] = motives
        components["motive_policy"] = motive_policy or "n1_role_goal_policy"
    if resumption:
        components["resumption"] = resumption
    if voice_return:
        components["voice_return"] = voice_return
    if listening:
        components["listening"] = listening
    if grounded_voice:
        components["grounded_voice"] = grounded_voice
    if basis_reader:
        components["basis_reader"] = basis_reader
    if affect_follow:
        components["affect_follow"] = affect_follow
    if stage_view:
        components["stage_view"] = stage_view
    if program_sketch:
        components["program_sketch"] = program_sketch
    if food_span:
        components["food_span"] = food_span
    if referent_share:
        components["referent_share"] = referent_share
    if self_view:
        components["self_view"] = self_view
    if cast_view:
        components["cast_view"] = cast_view
    if affective:
        components["affective"] = affective
    if verbatim:
        components["verbatim"] = verbatim
    if attribution:
        components["attribution"] = citation_name if citation else "n1_attribution"
    attach(app, authority, journal_folder or ROOT / "adapters" / "chat_reviews", components)

    def conversation():
        seed = 0
        if speech_variation:
            from secrets import randbelow

            from .dialogue_voice import VARIANTS

            seed = randbelow(VARIANTS)
        if proactive:
            from .initiative_runtime import InitiatedConversation

            candidate = InitiatedConversation(app.state.network)
            candidate.speech_seed = seed
            if grounded_voice:
                from secrets import randbelow

                from .grounded_voice import SAMPLES

                candidate.opening_seed = randbelow(SAMPLES * SAMPLES)
            return candidate
        candidate = Conversation(app.state.network)
        candidate.speech_seed = seed
        return candidate

    def next_tick(output):
        if not proactive:
            if output["move"] == "wait":
                return None
            return time.monotonic() + (next_delay if output["tick"] else delay)
        if output["pending_work"]:
            return time.monotonic() + min(delay, 2.25)
        interval = {
            "soon": min(delay, 2.75),
            "normal": min(delay, 5.5),
            "later": min(delay, 10.5),
            "rest": max(delay, 45),
        }
        # A distinct focus policy may still be active after the general controller rests.
        # Wake it for a decision. This never forces a message.
        seconds = interval[output["pace"]]
        if output.get("pending_focus"):
            seconds = min(seconds, interval["normal"])
        return time.monotonic() + seconds

    @app.get("/")
    def home():
        html = (ROOT / "dialogue_web.html").read_text(encoding="utf8")
        if utterance_scope:
            html = html.replace('maxlength="94"', 'maxlength="384"').replace(" / 94", " / 384")
        return HTMLResponse(
            html,
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": f"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self' ws://{authority}; img-src data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            },
        )

    @app.websocket("/session")
    async def session(ws: WebSocket):
        if ws.headers.get("host") != authority or ws.headers.get("origin") != "http://" + authority:
            await ws.close(code=1008)
            return
        if app.state.connections >= CAPACITY:
            await ws.close(code=1013)
            return
        await ws.accept()
        app.state.connections += 1
        import sqlite3

        from .chat_journal import Recording

        log = Recording(app.state.journal, components)

        observe = ws.query_params.get("activity") == "1"
        store = app.state.profiles
        profile = None
        start_turn = 0
        profile_errors = (
            ValueError,
            RuntimeError,
            sqlite3.Error,
            OSError,
            OverflowError,
            KeyError,
            IndexError,
            TypeError,
            EOFError,
            pickle.UnpicklingError,
        )

        stream = None
        pump = None
        sending = asyncio.Lock()

        async def publish(event, epoch=None):
            if event["type"] == "awareness" and ws.query_params.get("stream") != "1":
                return
            async with sending:
                if epoch is None or (stream and stream.epoch == epoch and stream.ready):
                    await ws.send_json(event)

        async def deliver(payload):
            nonlocal profile
            if day_memory and payload["type"] in ("ready", "step", "profile", "day", "reset", "undo"):
                from .day_memory import statistics

                c.day_memory = c.system.day_reader.advance(c.day_memory, day.toordinal())
                payload["day_memory"] = statistics(c.day_memory)
            if interaction and payload["type"] in ("ready", "step", "profile", "day", "reset", "undo"):
                from .interaction_session import metric

                if c.interaction_memory is not None:
                    c.interaction_memory = c.interaction_memory.consolidate(
                        c.system.interaction.synapses, day.toordinal()
                    )
                payload["interaction"] = metric(c, day.toordinal())
            if occasions and payload["type"] in ("ready", "step", "profile", "day", "reset", "undo"):
                diary = getattr(c, "diary", None)
                payload["occasions"] = dict(
                    recent=len(diary.rows) if diary else 0,
                    patterns=len(diary.habits) if diary else 0,
                    parameters=diary.count() if diary else 0,
                    slow=sum(h.size() for h in diary.habits) if diary else 0,
                )
            if outcomes and payload["type"] in ("ready", "step", "profile", "day", "reset", "undo"):
                from .outcome_memory import Experience
                from .outcome_runtime import metrics

                payload["outcomes"] = metrics(getattr(c, "outcome_state", None) or Experience())
            if profile and payload["type"] in ("step", "day", "undo") and not payload.get("tick"):
                # Only accepted user changes update persistent weights. No speculative or automatic ticks.
                try:
                    profile = store.save(profile, c, day)
                    payload["profile"] = profile.status(c)
                except profile_errors:
                    profile = None
                    payload["profile"] = dict(enabled=False, failed=True)
            if payload["type"] in ("step", "day", "undo", "auto", "exercise", "calibration"):
                try:
                    meta = log.accept(item, payload)
                    if meta is not None:
                        payload["journal"] = meta
                except (sqlite3.Error, OSError, ValueError):
                    log.enabled = False
                    payload["journal"] = dict(**log.status(), failed=True)
            if stream:
                if payload["type"] == "step":
                    joined = await stream.accept(c, day, payload)
                    if joined:
                        payload["attention_result"] = joined
                elif payload["type"] in ("reset", "day", "undo", "exercise", "calibration") or (
                    payload["type"] == "profile" and not payload["profile"].get("failed")
                ):
                    stream.reset(c, day)
                elif payload["type"] in ("error", "profile") and not stream.ready:
                    stream.reset(c, day)
            delivered_epoch = stream.epoch if stream else None
            await publish(payload)
            if stream and payload.get("attention_result"):
                stream.record_public(delivered_epoch, payload["attention_result"])

        async def activity(phase=None):
            info = {} if not observe else {"background": background}
            if phase:
                if not observe:
                    return
                info["phase"] = phase
            await deliver(dict(type="activity", idle=item.action == "tick", **info))

        inbox = asyncio.Queue(maxsize=12)
        pending = 0

        async def listen():
            nonlocal pending
            try:
                while True:
                    packet = await ws.receive_text()
                    try:
                        item = (ScopedEvent if utterance_scope else Event).model_validate_json(packet)
                    except ValidationError:
                        item = None
                    if stream and item and item.action not in ("auto", "journal", "discard_log"):
                        stream.interrupt()
                    pending += 1
                    await inbox.put(item)
            except (WebSocketDisconnect, RuntimeError, KeyError):
                pending += 1
                await inbox.put(False)

        reader = asyncio.create_task(listen())
        auto = True
        day = date.today()
        c = conversation()
        if attention and (autonomy or ws.query_params.get("stream") == "1"):
            from .attention_stream import Proposal, Stream, clear_recall
            from .impulse_session import Offer

            stream = Stream(
                app.state.attention,
                app.state.network,
                publish,
                inbox,
                tempo=app.state.tempo,
                composer=app.state.composer,
            )
            stream.reset(c, day)
            pump = asyncio.create_task(stream.run())
        deadline = None
        last_user = time.monotonic()
        exercises = {}
        if proactive:
            from .interactive_task import CASES, DeviceEpisode

            exercises = CASES
        try:
            await deliver(
                dict(
                    type="ready",
                    can_save_review=True,
                    attention=stream.level if stream else None,
                    autonomy=bool(autonomy and stream),
                    continuous=bool(stream and stream.impulse is not None),
                    ambient=app.state.ambient.background_stats() if app.state.ambient else None,
                    journal_available=journal,
                    growth_enabled=growth,
                    profiles_available=profiles,
                    version=version,
                    associative=associative,
                    proactive=proactive,
                    turn_taking=turn_taking,
                    facts=facts,
                    stance=stance,
                    policy=policy,
                    reflection=reflection,
                    chronology=chronology,
                    scope=scope,
                    theatre=theatre,
                    afterthought=afterthought,
                    exercises=exercises,
                    auto=auto,
                    day=str(day),
                    idle_seconds=delay,
                    options=OPTIONS,
                )
            )
            while True:
                now = time.monotonic()
                # A connected observer has its own ongoing, bounded work.
                expiry = now + TTL if stream and stream.level != "off" else last_user + TTL
                if now >= expiry:
                    await ws.close(code=1001)
                    return
                timer = min(deadline, expiry) if deadline is not None else expiry
                background = False
                try:
                    item = await asyncio.wait_for(inbox.get(), timeout=max(0.001, timer - now))
                except TimeoutError:
                    if time.monotonic() >= expiry:
                        continue
                    item = Event(action="tick")
                    background = True
                if item is False:
                    return
                if stream and isinstance(item, (Proposal, Offer)):
                    if item.attach(c, day, stream, auto):
                        # Wake the existing writer for a decision. It can
                        # defer or discard it, and fresh input takes priority.
                        due = time.monotonic() + 0.25
                        deadline = due if deadline is None else min(due, deadline)
                    continue
                if item is None:
                    await deliver(
                        dict(
                            type="error",
                            message=("这条输入无法处理。每次最多 384 个字符。" if utterance_scope else
                                     "这条输入无法处理。请分成更短的句子，每次不超过 94 个编码符号。"),
                        )
                    )
                    continue
                if not background:
                    last_user = time.monotonic()
                if item.action == "attention":
                    if stream is None:
                        await deliver(dict(type="error", message="当前连接没有开启持续思考。"))
                    elif item.intensity == "auto" and not autonomy:
                        await deliver(dict(type="error", message="当前服务没有载入自主调节模型。"))
                    else:
                        if item.intensity == "off" and stream.impulse is None:
                            clear_recall(c, forget=True)
                        c.impulse_offer = None
                        stream.set_level(item.intensity)
                        await deliver(dict(type="attention", attention=stream.level))
                    continue
                if item.action in ("profile", "forget_profile"):
                    if store is None:
                        await deliver(dict(type="error", message="当前服务未启用经验档案。"))
                        continue
                    try:
                        candidate = conversation()
                        current = date.today()
                        if item.action == "forget_profile":
                            if not profile:
                                raise ValueError("no active profile")
                            store.remove(profile)
                            selected = None
                        elif item.enabled:
                            selected, current = store.load(item.handle, candidate, current)
                        else:
                            selected = None
                    except profile_errors:
                        await deliver(
                            dict(type="profile", profile=dict(enabled=bool(profile), failed=True))
                        )
                        continue
                    c, day, profile = candidate, current, selected
                    start_turn = c.turn
                    deadline = None
                    log.rotate()
                    info = profile.status(c) if profile else dict(enabled=False)
                    if profile:
                        info["handle"] = profile.handle
                    await deliver(
                        dict(
                            type="profile",
                            profile=info,
                            erased=item.action == "forget_profile",
                            day=str(day),
                            journal=log.status() if journal else None,
                        )
                    )
                    continue
                if item.action in ("journal", "discard_log"):
                    if log.journal is None:
                        await deliver(dict(type="error", message="此服务未启用本机对话日志。"))
                        continue
                    if item.action == "discard_log":
                        if log.key:
                            try:
                                log.journal.delete(log.key)
                            except sqlite3.Error:
                                await deliver(dict(type="error", message="本次日志删除失败。"))
                                continue
                        log.rotate()
                        log.enabled = False
                    else:
                        if item.enabled and not log.enabled:
                            log.rotate()
                        log.enabled = item.enabled
                    await deliver(dict(type="journal", journal=log.status()))
                    continue
                if item.action == "reset":
                    log.rotate()
                    candidate = conversation()
                    current = date.today()
                    if profile:
                        try:
                            profile, current = store.load(profile.handle, candidate, current)
                        except profile_errors:
                            await deliver(dict(type="error", message="档案载入失败，已保留当前会话。"))
                            continue
                    c, day = candidate, current
                    start_turn = c.turn
                    deadline = None
                    await deliver(
                        dict(
                            type="reset",
                            profile=profile.status(c) if profile else None,
                            day=str(day),
                            auto=auto,
                            journal=log.status() if journal else None,
                        )
                    )
                    continue
                if item.action == "calibrate":
                    if not proactive or c.simulation is not None:
                        await deliver(dict(type="error", message="请在模拟结束后再切换设备经验。"))
                        continue
                    from .gauge_memory import GaugeMemory

                    try:
                        c.gauges = GaugeMemory.restore(item.calibration)
                    except ValueError:
                        await deliver(dict(type="error", message="设备经验格式不正确，未加载。"))
                        continue
                    c.undo = c.latest = None
                    await deliver(dict(type="calibration", calibration=c.gauges.snapshot()))
                    continue
                if item.action in ("exercise", "stop"):
                    if not proactive or (item.action == "exercise" and item.exercise not in exercises):
                        await deliver(dict(type="error", message="当前会话没有这个模拟任务。"))
                        continue
                    previewed = getattr(c, "preview", None) is not None
                    cancelled = pending_plan(c) or c.simulation is not None
                    c.simulation = DeviceEpisode(item.exercise) if item.action == "exercise" else None
                    c.latest = c.undo = None
                    c.clear_plan()
                    deadline = time.monotonic() + min(delay, 1.0) if auto and c.simulation else None
                    await deliver(
                        dict(
                            type="exercise",
                            case=item.exercise,
                            active=c.simulation is not None,
                            **(
                                {"plan_cancelled": cancelled, "preview_discarded": previewed}
                                if observe
                                else {}
                            ),
                        )
                    )
                    continue
                if item.action == "auto":
                    auto = item.enabled
                    if stream:
                        stream.allow_speech = auto
                        if not auto:
                            c.impulse_offer = None
                    if stream and not auto:
                        clear_recall(c, forget=False)
                    deadline = (
                        time.monotonic() + delay
                        if auto and (c.turn > start_turn or getattr(c, "simulation", None))
                        else None
                    )
                    await deliver(dict(type="auto", auto=auto))
                    continue
                if item.action in ("feedback", "undo"):
                    try:
                        if item.action == "feedback":
                            async with app.state.lock:
                                started = time.perf_counter_ns()
                                candidate, output = await run_in_threadpool(
                                    c.correct, item.turn, item.intent
                                )
                                if proactive:
                                    from .deliberation import explain

                                    explain(c, candidate, None, day, output, started)
                            c = candidate
                            await deliver(dict(type="step", input="", day=str(day), **output))
                        else:
                            c = c.rollback(item.turn)
                            await deliver(
                                dict(type="undo", turn=c.turn, adapted=c.adaptation.parameters)
                            )
                        deadline = None
                    except ValueError:
                        await deliver(
                            dict(type="error", message="当前轮次已变化，请针对最新一条消息反馈。")
                        )
                    continue
                if item.action == "advance":
                    if item.days > (date.max - day).days:
                        await deliver(dict(type="error", message="日期超出可用范围。"))
                        continue
                    previewed = getattr(c, "preview", None) is not None
                    cancelled = pending_plan(c)
                    day += timedelta(days=item.days)
                    if proactive:
                        c.clear_plan(new_day=True)
                    c.latest = c.undo = None
                    deadline = None
                    await deliver(
                        dict(
                            type="day",
                            day=str(day),
                            days=item.days,
                            **(
                                {"plan_cancelled": cancelled, "preview_discarded": previewed}
                                if observe
                                else {}
                            ),
                        )
                    )
                    continue
                if item.action == "tick" and c.turn <= start_turn and not getattr(c, "simulation", None):
                    deadline = None
                    await deliver(dict(type="error", message="先说一句话，再观察空闲动作。"))
                    continue
                old_preview = getattr(c, "preview", None)
                planned = pending_plan(c)
                crossed_day = date.today() > day
                if crossed_day:
                    day = date.today()
                    if proactive:
                        c.clear_plan(new_day=True)
                    c.latest = c.undo = None
                snapshot = pending
                await activity()
                try:
                    async with app.state.lock:
                        if background and (snapshot != pending or not inbox.empty()):
                            await activity("cancelled")
                            continue
                        compute = infer
                        if (
                            item.text
                            and stream
                            and stream.composer is not None
                            and stream.level != "off"
                        ):
                            idea = stream.visible_idea(c.turn, day)
                            compute = partial(infer, idea=(stream.composer, idea))
                        if (
                            stream
                            and stream.flow is not None
                            and not crossed_day
                            and stream.flow.context.turn == c.turn
                        ):
                            compute = partial(compute, flow=stream.flow, allow_speech=auto)
                        if occasions and stream and auto and stream.level != "off" and item.text:
                            compute = partial(compute, defer_occasion=True)
                        if observe:
                            branch, output = await traced(compute, c, item.text or None, day, activity)
                        else:
                            branch, output = await run_in_threadpool(compute, c, item.text or None, day)
                except (ValueError, OverflowError):
                    deadline = None
                    await deliver(
                        dict(type="error", message="这句超出当前模型可处理的范围。请分成短句再试。")
                    )
                    continue
                # An external action arriving during a background read invalidates the speculative snapshot.
                if background and (snapshot != pending or not inbox.empty()):
                    await activity("cancelled")
                    continue
                if observe:
                    cancelled = planned and (
                        crossed_day
                        or (
                            bool(item.text)
                            and not pending_plan(branch)
                            and not output.get("resumed")
                            and not output.get("voluntary")
                        )
                    )
                    output.update(
                        background=background,
                        plan_cancelled=cancelled,
                        preview_discarded=old_preview is not None
                        and old_preview is not getattr(branch, "preview", None)
                        and not output.get("used_preview"),
                    )
                c = branch
                await deliver(dict(type="step", input=item.text, day=str(day), **output))
                deadline = next_tick(output) if auto and (c.turn or output.get("pending_work")) else None
        except WebSocketDisconnect:
            pass
        finally:
            if pump is not None:
                pump.cancel()
                with suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                    await pump
            reader.cancel()
            with suppress(asyncio.CancelledError):
                await reader
            app.state.connections -= 1

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--associative", action="store_true")
    parser.add_argument("--proactive", action="store_true")
    parser.add_argument("--turn-taking", action="store_true")
    parser.add_argument(
        "--floor-name",
        choices=(
            "n1_turns",
            "n1_interval",
            "n1_handoff",
            "n1_dialogic",
            "n1_attendance",
            "n1_listening",
            "n1_participation",
            "n1_voice_coupled",
            "n1_resumption",
        ),
        default="n1_dialogic",
    )
    parser.add_argument(
        "--theatre",
        choices=(
            "n1_stage",
            "n1_perform",
            "n1_cast",
            "n1_props",
            "n1_viewpoint",
            "n1_nuance",
            "n1_discourse",
            "n1_shared",
            "n1_recipient",
        ),
    )
    parser.add_argument(
        "--facts",
        choices=(
            "n1_facts",
            "n1_cues",
            "n1_reading",
            "n1_paths",
            "n1_trails",
            "n1_anchor",
            "n1_participant",
            "n1_relay",
            "n1_everyday",
            "n1_committee",
        ),
    )
    parser.add_argument("--afterthought", action="store_true")
    parser.add_argument("--reflection", action="store_true")
    parser.add_argument("--chronology", action="store_true")
    parser.add_argument("--scope", action="store_true")
    parser.add_argument("--journal", action="store_true")
    parser.add_argument("--growth", action="store_true")
    parser.add_argument("--attribution", action="store_true")
    parser.add_argument("--citation", action="store_true")
    parser.add_argument(
        "--citation-name", choices=("n1_citation", "n1_citation_quoted"), default="n1_citation"
    )
    parser.add_argument("--verbatim")
    parser.add_argument("--affective")
    parser.add_argument("--self-view")
    parser.add_argument("--cast-view", choices=("n1_discourse_dual",))
    parser.add_argument("--retention")
    parser.add_argument("--imprint")
    parser.add_argument("--reader")
    parser.add_argument("--attention")
    parser.add_argument("--autonomy")
    parser.add_argument("--reverie", default="n1_reverie_trace")
    parser.add_argument("--reinstatement")
    parser.add_argument("--claims")
    parser.add_argument("--place-view", default="n1_place_view")
    parser.add_argument(
        "--places",
        choices=("statement_source_refined", "statement_source_composed", "statement_source_spans",
                 "statement_source_motion", "statement_source_spatiala", "statement_source_observedb",
                 "statement_source_observedc"),
    )
    parser.add_argument("--situational")
    parser.add_argument("--practical", action="store_true")
    parser.add_argument("--practical-v2", action="store_true")
    parser.add_argument("--occasions", action="store_true")
    parser.add_argument("--trace-context", help="Optional learned habit and dated-episode reader")
    parser.add_argument("--grounded-voice", choices=("n1_grounded_voice_b",))
    parser.add_argument("--basis-reader", choices=("n1_recall_basis_a", "n1_recall_basis_b"))
    parser.add_argument("--affect-follow", choices=("n1_affect_follow_a", "n1_affect_follow_c"))
    parser.add_argument("--episode-reader")
    parser.add_argument("--stage-view", choices=("n1_stage_view_a", "n1_stage_view_b", "n1_stage_view_g", "n1_stage_view_k", "n1_stage_view_o", "n1_stage_view_r", "n1_stage_view_u"))
    parser.add_argument("--program-sketch", choices=("n1_program_sketch_factors",))
    parser.add_argument("--speech-variation", action="store_true")
    parser.add_argument("--food-span", choices=("n1_food_span_a", "n1_food_span_b", "n1_food_span_c"))
    parser.add_argument("--interaction", action="store_true")
    parser.add_argument("--choices", action="store_true")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--moments", action="store_true")
    parser.add_argument("--word-use", action="store_true")
    parser.add_argument("--exchange", action="store_true")
    parser.add_argument("--gesture", action="store_true")
    parser.add_argument("--contrast", action="store_true")
    parser.add_argument("--adjustment", action="store_true")
    parser.add_argument("--reception", action="store_true")
    parser.add_argument("--sharing", action="store_true")
    parser.add_argument("--listening")
    parser.add_argument("--voice-return", choices=("n1_voice_return", "n1_voice_return_continuity"))
    parser.add_argument("--referent-share", choices=("n1_referent_share",))
    parser.add_argument("--turn-link", choices=("n1_turn_link_final",))
    parser.add_argument("--episode-graph", action="store_true")
    parser.add_argument("--utterance-scope", choices=("utterance_scope", "utterance_scope_v2", "utterance_scope_v3", "utterance_scope_v4", "utterance_scope_v6"))
    parser.add_argument("--day-memory", choices=("days9", "days10", "days11", "days12", "days13", "days14", "days15", "days16"))
    parser.add_argument("--role-follow", action="store_true")
    parser.add_argument("--role-description", choices=(
        "n1_role_description_g", "n1_role_focus_a", "n1_role_focus_c", "n1_role_focus_d",
        "n1_role_focus_g", "n1_role_focus_h", "n1_role_focus_i", "n1_role_focus_j", "n1_role_focus_k",
        "n1_role_focus_l", "n1_role_focus_m",
    ))
    parser.add_argument("--outcomes")
    parser.add_argument("--frames")
    parser.add_argument("--resumption")
    parser.add_argument("--quantities")
    parser.add_argument("--motives")
    parser.add_argument("--motive-policy")
    parser.add_argument("--profiles", action="store_true")
    parser.add_argument("--profile-folder", type=Path, help="Use an isolated profile directory")
    parser.add_argument(
        "--topic",
        choices=(
            "n1_predicate",
            "n1_preference",
            "n1_framing",
            "n1_redirect",
            "n1_meaning",
            "n1_discourse_depth",
        ),
        default="n1_predicate",
    )
    parser.add_argument(
        "--policy", choices=("n1_mind", "n1_concurrent", "n1_revisions"), default="n1_mind"
    )
    parser.add_argument(
        "--stance", choices=("n1_stance", "n1_tone", "n1_felt", "n1_reappraise", "n1_polarity")
    )
    parser.add_argument(
        "--version",
        choices=[
            "n1_perception",
            "n1_expressive",
            "n1_resonance",
            "n1_attuned",
            "n1_coherence",
            "n1_speaker",
            "n1_attentive",
        ],
        default="n1_resonance",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    uvicorn.run(
        create_app(
            args.port,
            args.version,
            associative=args.associative,
            proactive=args.proactive,
            turn_taking=args.turn_taking,
            floor_name=args.floor_name,
            facts=args.facts,
            theatre=args.theatre,
            afterthought=args.afterthought,
            stance=args.stance,
            reflection=args.reflection,
            chronology=args.chronology,
            scope=args.scope,
            journal=args.journal,
            growth=args.growth,
            attribution=args.attribution,
            citation=args.citation,
            citation_name=args.citation_name,
            verbatim=args.verbatim,
            affective=args.affective,
            self_view=args.self_view,
            cast_view=args.cast_view,
            retention=args.retention,
            imprint=args.imprint,
            reader=args.reader,
            attention=args.attention,
            autonomy=args.autonomy,
            reverie=args.reverie,
            reinstatement=args.reinstatement,
            frames=args.frames,
            claims=args.claims,
            places=args.places,
            place_view=args.place_view,
            situational=args.situational,
            outcomes=args.outcomes,
            practical=args.practical,
            practical_v2=args.practical_v2,
            occasions=args.occasions,
            trace_context=args.trace_context,
            grounded_voice=args.grounded_voice,
            basis_reader=args.basis_reader,
            affect_follow=args.affect_follow,
            episode_reader=args.episode_reader,
            stage_view=args.stage_view,
            program_sketch=args.program_sketch,
            speech_variation=args.speech_variation,
            food_span=args.food_span,
            interaction=args.interaction,
            choices=args.choices,
            reference=args.reference,
            moments=args.moments,
            word_use=args.word_use,
            exchange=args.exchange,
            gesture=args.gesture,
            contrast=args.contrast,
            adjustment=args.adjustment,
            reception=args.reception,
            sharing=args.sharing,
            voice_return=args.voice_return,
            listening=args.listening,
            referent_share=args.referent_share,
            role_follow=args.role_follow,
            role_description=args.role_description,
            day_memory=args.day_memory,
            episode_graph=args.episode_graph,
            utterance_scope=args.utterance_scope,
            turn_link=args.turn_link,
            resumption=args.resumption,
            quantities=args.quantities,
            motives=args.motives,
            motive_policy=args.motive_policy,
            profiles=args.profiles,
            profile_folder=args.profile_folder,
            topic=args.topic,
            policy=args.policy,
        ),
        host=HOST,
        port=args.port,
        access_log=False,
        proxy_headers=False,
        ws_max_size=4096,
        ws_max_queue=16,
    )
