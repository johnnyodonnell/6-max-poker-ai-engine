import { useLayoutEffect, useRef } from "react";
import { dollars } from "../money";
import type { Player as PlayerType, Phase } from "../types";
import Card from "./Card";
import { SEAT_POS, at } from "./layout";
import { THINK_DONE_MS, type Thinking } from "../hooks/useGameState";
import "./PlayerSeat.css";

// The drain halves its speed each time it reaches halfway to empty: it takes
// as long to go from 1 to 1/2 as from 1/2 to 1/4, and so on, so it never runs
// out on its own. A quarter is left at the expected solve time, i.e. each
// halving takes half of it. The keyframes stop after THINK_HALVINGS halvings,
// far below a pixel.
const THINK_HALVINGS = 40;
const THINK_DRAIN: Keyframe[] = Array.from({ length: THINK_HALVINGS + 1 }, (_, k) => ({
  transform: `scaleX(${2 ** -k})`,
}));

// The thinking bar: drains while the box solves this seat's move, slowing
// down so it never runs out first, then runs out quickly once the move is in.
function ThinkBar({ thinking, name }: { thinking: Thinking; name: string }) {
  const fill = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    fill.current?.animate(THINK_DRAIN, {
      duration: (thinking.ms / 2) * THINK_HALVINGS,
      easing: "linear",
      fill: "forwards",
    });
  }, [thinking.id, thinking.ms]);
  useLayoutEffect(() => {
    const el = fill.current;
    if (!thinking.done || !el) return;
    // Freeze the drain where it is and run out from there (scaleX to scaleX:
    // from a matrix, the browser can't interpolate to a zero scale and jumps).
    for (const a of el.getAnimations()) a.pause();
    const m = getComputedStyle(el).transform;
    const from = m && m !== "none" ? new DOMMatrixReadOnly(m).a : 1;
    el.animate([{ transform: `scaleX(${from})` }, { transform: "scaleX(0)" }], {
      duration: THINK_DONE_MS,
      easing: "ease-in",
      fill: "forwards",
    });
  }, [thinking.id, thinking.done]);
  return (
    <div className="seat-think" role="progressbar" aria-label={`${name} is thinking`}>
      <div ref={fill} key={thinking.id} className="seat-think-fill" />
    </div>
  );
}

const ACTION_LABELS: Record<NonNullable<PlayerType["lastAction"]>, string> = {
  fold: "Fold",
  check: "Check",
  call: "Call",
  bet: "Bet",
  raise: "Raise",
  allin: "All-In",
};

// The tab above the plate: the last action this street, a FOLD that sticks for
// the rest of the hand, MUCK for a beaten hand not shown at showdown, ALL-IN,
// or the SB/BB badge until the blind acts.
function seatLabel(player: PlayerType): { text: string; kind: string } | null {
  if (player.status === "eliminated") return { text: "Out", kind: "muted" };
  if (player.status === "folded") return { text: "Fold", kind: "muted" };
  if (player.mucked) return { text: "Muck", kind: "muted" };
  if (player.lastAction) {
    const a = player.lastAction;
    const kind =
      a === "allin" ? "allin" : a === "bet" || a === "raise" ? "aggressive" : "passive";
    return { text: ACTION_LABELS[a], kind };
  }
  if (player.status === "all_in") return { text: "All-In", kind: "allin" };
  if (player.blind) return { text: player.blind, kind: "blind" };
  return null;
}

interface PlayerSeatProps {
  player: PlayerType;
  isWinner: boolean;
  phase: Phase;
  position: number;
  isActing: boolean;
  showdown: boolean;
  faceUp?: boolean;
  // Set while this seat's decision is solved live on the box: a bar under
  // the plate that empties over `thinking.ms`.
  thinking?: Thinking | null;
}

export default function PlayerSeat({
  player,
  isWinner,
  phase,
  position,
  isActing,
  showdown,
  faceUp,
  thinking = null,
}: PlayerSeatProps) {
  const folded = player.status === "folded";
  const out = player.status === "eliminated";
  const mucked = player.mucked;

  // Reveal opponents' cards only at a real showdown. A hand won because everyone
  // else folded is not a showdown, so the winner keeps their cards concealed,
  // and a beaten hand that didn't have to be shown is mucked face down.
  const revealAll = showdown || phase === "showdown" ? !folded && !out && !mucked : false;
  const showCards = faceUp ? !out : revealAll || player.isHuman;
  // Like CoinPoker, a folded hand leaves the table...
  const hasCards = player.holeCards.length > 0 && !folded && !out;
  // ...but you can still peek at your own folded cards by hovering the seat.
  const canPeek = player.holeCards.length > 0 && folded && showCards;
  // In debug view the bots' folded cards stay up (dimmed), no hover needed.
  const foldedClass = faceUp && !player.isHuman ? "folded-shown" : "folded-peek";

  const classNames = [
    "seat",
    player.isHuman ? "is-human" : "",
    out ? "eliminated" : "",
    folded ? "folded" : "",
    mucked ? "mucked" : "",
    isWinner ? "is-winner" : "",
    isActing ? "is-acting" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const label = seatLabel(player);

  return (
    <div className={classNames} style={at(SEAT_POS[position])}>
      {(hasCards || canPeek) && (
        <div className={canPeek ? `seat-cards ${foldedClass}` : "seat-cards"}>
          {player.holeCards.map((card, i) => (
            <Card
              key={i}
              card={card}
              faceDown={!showCards}
              size={player.isHuman ? "lg" : "sm"}
            />
          ))}
        </div>
      )}
      <div className="seat-plate">
        <div className="seat-name">{player.name}</div>
        <div className="seat-stack">{dollars(player.chips)}</div>
      </div>
      {thinking && <ThinkBar thinking={thinking} name={player.name} />}
      {label && <div className={`seat-label label-${label.kind}`}>{label.text}</div>}
    </div>
  );
}
