import {networkInterfaces} from 'node:os';
import express from 'express';
import {createServer} from 'node:http';
import {WebSocketServer,WebSocket} from 'ws';
import {build} from 'esbuild';
const app=express();
app.get('/client.js',async (_,res)=>{const b=await build({entryPoints:['client.ts'],bundle:true,write:false});res.type('js').send(b.outputFiles[0].text)});
app.use(express.static('public'));
const server=createServer(app);
const wss=new WebSocketServer({server,maxPayload:65536});
const rooms=new Map<string,Set<WebSocket>>();
wss.on('connection',socket=>{
 let room:string|undefined;
 socket.on('message',raw=>{try{
 const m=JSON.parse(raw.toString());
 if(m.type==='join'&&!room&&typeof m.room==='string'){
 const peers=rooms.get(m.room)??new Set<WebSocket>();
 if(peers.size>=2){socket.send(JSON.stringify({type:'error',message:'Room full'}));return}
 room=m.room as string;rooms.set(room,peers);peers.add(socket);socket.send(JSON.stringify({type:'joined'}));return;
 }
 if(room&&['offer','answer','ice'].includes(m.type))for(const peer of rooms.get(room)??[])if(peer!==socket&&peer.readyState===WebSocket.OPEN)peer.send(JSON.stringify(m));
 }catch{socket.send(JSON.stringify({type:'error',message:'Invalid message'}))}});
 socket.on('close',()=>{if(room){const peers=rooms.get(room);peers?.delete(socket);if(!peers?.size)rooms.delete(room)}});
});
server.listen(3000,'0.0.0.0',()=>{
 console.log('Local: http://localhost:3000');
 for(const [name,addresses] of Object.entries(networkInterfaces())){
  for(const addr of addresses??[]){
   if(addr.family!=='IPv4'||addr.internal)continue;
   console.log(`Network (${name}): http://${addr.address}:3000`);
   console.log(`Phone microphone (requires configured trusted Nginx HTTPS): https://${addr.address}:8443`);
  }
 }
 console.log('Use the Wi-Fi interface address; HTTP LAN access does not enable microphone capture.');
});
