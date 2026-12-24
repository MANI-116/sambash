const el=<T extends HTMLElement>(id:string)=>document.getElementById(id) as T;
const log=(v:unknown)=>{el('log').textContent+=JSON.stringify(v)+'\n'};
const ws=new WebSocket(location.origin.replace(/^http/,'ws'));
const pc=new RTCPeerConnection({iceServers:[{urls:'stun:stun.l.google.com:19302'}]});
let channel:RTCDataChannel|undefined;
let pending:RTCIceCandidateInit[]=[];
const send=(m:unknown)=>ws.send(JSON.stringify(m));
const bind=(c:RTCDataChannel)=>{channel=c;c.onmessage=e=>log({data:e.data});c.onopen=()=>log('Data channel open')};
pc.ondatachannel=e=>bind(e.channel);
pc.onicecandidate=e=>{if(e.candidate)send({type:'ice',candidate:e.candidate.toJSON()})};
pc.onconnectionstatechange=()=>log({connection:pc.connectionState});
pc.ontrack=e=>{el<HTMLAudioElement>('remote').srcObject=e.streams[0]??new MediaStream([e.track])};
async function flush(){for(const c of pending)await pc.addIceCandidate(c);pending=[]}
let chain=Promise.resolve();
ws.onmessage=e=>{chain=chain.then(async()=>{
 const m=JSON.parse(e.data);log(m.type);
 if(m.type==='offer'){await pc.setRemoteDescription(m.sdp);await flush();await pc.setLocalDescription(await pc.createAnswer());send({type:'answer',sdp:pc.localDescription})}
 if(m.type==='answer'){await pc.setRemoteDescription(m.sdp);await flush()}
 if(m.type==='ice'){if(pc.remoteDescription)await pc.addIceCandidate(m.candidate);else pending.push(m.candidate)}
 if(m.type==='error')log(m.message);
 }).catch(e=>log(String(e)))};
el('join').onclick=()=>{if(ws.readyState===WebSocket.OPEN)send({type:'join',room:el<HTMLInputElement>('room').value})};
el('mic').onclick=async()=>{try{const s=await navigator.mediaDevices.getUserMedia({audio:true});for(const t of s.getTracks())pc.addTrack(t,s);el<HTMLButtonElement>('mic').disabled=true}catch(e){log(String(e))}};
el('call').onclick=async()=>{try{bind(pc.createDataChannel('chat'));await pc.setLocalDescription(await pc.createOffer());send({type:'offer',sdp:pc.localDescription})}catch(e){log(String(e))}};
el('send').onclick=()=>{if(channel?.readyState==='open')channel.send(el<HTMLInputElement>('message').value)};
setInterval(async()=>{if(pc.connectionState!=='connected')return;const stats=await pc.getStats();stats.forEach(s=>{if(s.type==='inbound-rtp'&&s.kind==='audio')log({jitterSeconds:s.jitter,packetsLost:s.packetsLost});if(s.type==='candidate-pair'&&s.nominated&&s.state==='succeeded')log({rttSeconds:s.currentRoundTripTime})})},5000);
