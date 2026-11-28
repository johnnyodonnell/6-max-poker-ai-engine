import "./DebugPanel.css";

interface DebugPanelProps {
  enabled: boolean;
  onToggle: () => void;
}

// The "Show cards" toggle: when on, the bots' cards are face up on the table
// (see App).
export default function DebugPanel({ enabled, onToggle }: DebugPanelProps) {
  return (
    <button className={`debug-toggle ${enabled ? "on" : ""}`} onClick={onToggle}>
      Show cards
    </button>
  );
}
