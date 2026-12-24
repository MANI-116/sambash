# Sambash — WebRTC playground

TypeScript experiments for an AI interview platform. Public repository: never commit credentials or candidate data.

## Run
Node.js 22+: `npm install`, then `npm run dev`. Open http://localhost:3000 in two tabs, join the same room, enable microphone in both, then click Call in one. Use headphones. Localhost is a secure context; remote microphone access requires HTTPS.

## Architecture
Browser A <-- WebRTC media/data --> Browser B. Both connect to a Node WebSocket signaling relay; the relay does not process audio. SDP and ICE candidates travel through signaling.

## Experiments
1. Inspect offer/answer and ICE logs.
2. Exchange audio and data-channel messages.
3. Observe RTT, jitter and packet loss via getStats.
4. Use OS network emulation (e.g. Linux tc netem on a dedicated test interface) to introduce delay/loss; browser HTTP throttling may not affect WebRTC media.
5. Next: authenticated rooms, TURN (coturn), ICE restart, server-side media peer, and AI interruption handling.

This is a local learning demo, not production-ready. No authentication, TURN, or server-side media processing yet.
