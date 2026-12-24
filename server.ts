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
server.listen(3000,'127.0.0.1',()=>console.log('http://localhost:3000'));
