import { useState, useCallback, useRef } from "react";
import type { BetAction, GameState } from "../types";
import {
  createTable,
  startHand,
  applyAction,
  advanceStreet,
} from "../engine/game";
import type { EngineState } from "../engine/game";
import { loadTable, saveTable } from "../engine/saved";
// The bots' engine. Swap this one import to plug in a different engine
// (engine/random.ts is the original random bot, not served).
import { bestMove, logHand, newMatch, thinkingMs } from "../engine/remote";
import { toGameState, fromBetAction } from "../engine/adapt";

// Thrown when a bot can't move; carries the state reached so far (e.g. a
// street dealt before the bot's decision) so the table shows where it stopped.
class AdvanceError extends Error {
  constructor(
    message: string,
    public state: EngineState,
  ) {
    super(message);
  }
}

// The bot's decision being solved live on the box: its seat, the solve's
// expected time (ms, paces the thinking bar), an id per decision (restarts
// the bar), and `done` once the move is in (the bar runs out, then the move
// shows).
export interface Thinking {
  seat: number;
  ms: number;
  id: number;
  done?: boolean;
}

// How long the thinking bar takes to run out once the move is in.
export const THINK_DONE_MS = 150;

// Run the engine forward until a human decision is required or the hand/match
// ends. Bots' moves are awaited (they come from the engine service), but there
// is no artificial pacing: the table updates once, when the run-out is done,
// except before a decision the box solves live, when `onThink` gets the state
// (so the table shows a newly dealt card while the bot thinks), then
// `onThought` lets the thinking bar run out once the move is in, and
// `onThink` gets null. Bounded by a generous step cap purely as a
// runaway-loop backstop.
async function advance(
  state: EngineState,
  onThink: (s: EngineState | null) => void,
  onThought: () => Promise<void>,
): Promise<EngineState> {
  let s = state;
  for (let step = 0; step < 10000; step++) {
    if (s.phase === "street-complete") {
      s = advanceStreet(s);
      continue;
    }
    if (s.phase === "betting") {
      const actor = s.players[s.toAct];
      if (actor && !actor.isHuman) {
        let action;
        const live = thinkingMs(s) > 0;
        if (live) onThink(s);
        try {
          action = await bestMove(s);
        } catch (err) {
          if (live) onThink(null);
          throw new AdvanceError(err instanceof Error ? err.message : String(err), s);
        }
        if (live) {
          await onThought();
          onThink(null);
        }
        s = applyAction(s, action);
        continue;
      }
    }
    break; // human to act, or hand-over / match-over / waiting
  }
  return s;
}

export function useGameState(): {
  gameState: GameState;
  dealHand: () => void;
  performAction: (action: BetAction) => void;
  newGame: () => void;
  retry: () => void;
  gameOver: boolean;
  isProcessingBots: boolean;
  thinking: Thinking | null;
  engineError: string | null;
} {
  const [engine, setEngine] = useState<EngineState>(loadTable);
  const [busy, setBusy] = useState(false);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [thinking, setThinking] = useState<Thinking | null>(null);
  const thinkId = useRef(0);
  const engineRef = useRef(engine);
  // Bumped by every new run (and New Game): a bot run that finishes after
  // it has been superseded is discarded.
  const generation = useRef(0);

  const set = useCallback((s: EngineState) => {
    engineRef.current = s;
    setEngine(s);
    saveTable(s);
  }, []);

  // Show `start`, then let the bots play until the human is up again.
  const run = useCallback(
    async (start: EngineState) => {
      const my = ++generation.current;
      set(start);
      setBusy(true);
      setEngineError(null);
      const onThink = (s: EngineState | null) => {
        if (generation.current !== my) return;
        if (!s) {
          setThinking(null);
          return;
        }
        if (s !== engineRef.current) set(s);
        setThinking({ seat: s.toAct, ms: thinkingMs(s), id: ++thinkId.current });
      };
      const onThought = async () => {
        if (generation.current !== my) return;
        setThinking((t) => (t ? { ...t, done: true } : t));
        await new Promise((resolve) => setTimeout(resolve, THINK_DONE_MS));
      };
      try {
        const end = await advance(start, onThink, onThought);
        if (generation.current !== my) return;
        set(end);
        logHand(end);
      } catch (err) {
        if (generation.current !== my) return;
        if (err instanceof AdvanceError) {
          set(err.state);
          setEngineError(err.message);
        } else {
          setEngineError(String(err));
        }
      }
      setBusy(false);
    },
    [set],
  );

  const dealHand = useCallback(() => {
    const s = engineRef.current;
    if (busy || engineError || (s.phase !== "waiting" && s.phase !== "hand-over")) return;
    void run(startHand(s));
  }, [busy, engineError, run]);

  const performAction = useCallback(
    (action: BetAction) => {
      const s = engineRef.current;
      if (busy || engineError || s.phase !== "betting" || !s.players[s.toAct]?.isHuman) return;
      void run(applyAction(s, fromBetAction(action, s)));
    },
    [busy, engineError, run],
  );

  // Ask the engine again from where the bot was stuck.
  const retry = useCallback(() => {
    if (busy) return;
    void run(engineRef.current);
  }, [busy, run]);

  const newGame = useCallback(() => {
    generation.current++;
    newMatch();
    set(createTable());
    setBusy(false);
    setThinking(null);
    setEngineError(null);
  }, [set]);

  return {
    gameState: toGameState(engine),
    dealHand,
    performAction,
    newGame,
    retry,
    gameOver: engine.phase === "match-over",
    isProcessingBots: busy,
    thinking,
    engineError,
  };
}
