(function(){
var ctx=null,master=null,dist=null,muted=false,bossMode=false,musicTimer=null,musicGain=null;
var BPM=132,BEAT=60/BPM;
var bassNotes=[41.2,41.2,43.65,41.2,49.0,41.2,58.27,55.0];
var step=0;

function init(){
  try{
    if(ctx)return;
    ctx=new(window.AudioContext||window.webkitAudioContext)();
    master=ctx.createGain();master.gain.value=0.35;
    dist=ctx.createWaveShaper();
    var c=new Float32Array(256);
    for(var i=0;i<256;i++){var x=i*2/256-1;c[i]=x*Math.abs(x)*0.8+Math.sin(x*3.14159)*0.2;}
    dist.curve=c;dist.oversample='4x';
    master.connect(dist);dist.connect(ctx.destination);
    if(ctx.state==='suspended')ctx.resume();
  }catch(e){}
}

function setMuted(b){muted=!!b;try{if(master)master.gain.value=muted?0:0.35;}catch(e){}}
function isMuted(){return muted;}
function setBossMode(b){bossMode=!!b;}

function osc(type,freq,dur,vol,dest){
  try{
    var o=ctx.createOscillator(),g=ctx.createGain();
    o.type=type;o.frequency.value=freq;
    g.gain.value=vol;g.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+dur);
    o.connect(g);g.connect(dest||master);o.start();o.stop(ctx.currentTime+dur);
    return o;
  }catch(e){return null;}
}

function noise(dur,vol,dest){
  try{
    var len=ctx.sampleRate*dur,buf=ctx.createBuffer(1,len,ctx.sampleRate),d=buf.getChannelData(0);
    for(var i=0;i<len;i++)d[i]=Math.random()*2-1;
    var s=ctx.createBufferSource(),g=ctx.createGain();
    s.buffer=buf;g.gain.value=vol;g.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+dur);
    s.connect(g);g.connect(dest||master);s.start();s.stop(ctx.currentTime+dur);
    return s;
  }catch(e){return null;}
}

function filter(type,freq,q,dest){
  try{var f=ctx.createBiquadFilter();f.type=type;f.frequency.value=freq;f.Q.value=q||1;f.connect(dest||master);return f;}catch(e){return master;}
}

function sweep(type,f1,f2,dur,vol){
  try{
    var o=ctx.createOscillator(),g=ctx.createGain();
    o.type=type;o.frequency.value=f1;o.frequency.exponentialRampToValueAtTime(f2,ctx.currentTime+dur);
    g.gain.value=vol;g.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+dur);
    o.connect(g);g.connect(master);o.start();o.stop(ctx.currentTime+dur);
  }catch(e){}
}

function kick(dest){
  try{
    var o=ctx.createOscillator(),g=ctx.createGain(),t=ctx.currentTime;
    o.type='sine';o.frequency.setValueAtTime(145,t);o.frequency.exponentialRampToValueAtTime(34,t+0.14);
    g.gain.setValueAtTime(0.85,t);g.gain.exponentialRampToValueAtTime(0.001,t+0.16);
    o.connect(g);g.connect(dest||master);o.start(t);o.stop(t+0.17);
    noise(0.025,0.35,dest||master);
  }catch(e){}
}
function snare(dest){
  try{var hp=filter('highpass',900,1,dest||master);noise(0.11,0.45,hp);osc('triangle',190,0.06,0.35,dest||master);}catch(e){}
}
function hihat(dest){
  try{var f=filter('highpass',8000,2,dest||master);noise(0.035,0.18,f);}catch(e){}
}

function startMusic(){
  if(!ctx)init();if(!ctx||musicTimer)return;
  try{musicGain=ctx.createGain();musicGain.gain.value=0.38;musicGain.connect(master);}catch(e){return;}
  step=0;
  var interval=BEAT*1000/2;
  musicTimer=setInterval(function(){
    try{
      if(muted||!musicGain)return;
      var t=ctx.currentTime;
      var oct=bossMode?0.75:1;
      var note=bassNotes[step%bassNotes.length]*oct;
      if(step%2===0){
        var o=ctx.createOscillator(),g=ctx.createGain();
        var lp=ctx.createBiquadFilter();
        lp.type='lowpass';lp.frequency.value=bossMode?520:320;lp.Q.value=4;
        o.type='sawtooth';o.frequency.value=note;
        g.gain.setValueAtTime(0.45,t);g.gain.exponentialRampToValueAtTime(0.001,t+BEAT*0.85);
        o.connect(lp);lp.connect(g);g.connect(musicGain);o.start(t);o.stop(t+BEAT*0.9);
      }
      if(step%4===0)kick(musicGain);
      if(step%4===2)snare(musicGain);
      if(step%2===1)hihat(musicGain);
      if(bossMode&&step%8===6){
        var o2=ctx.createOscillator(),g2=ctx.createGain();
        o2.type='square';o2.frequency.value=note*2;
        g2.gain.setValueAtTime(0.18,t);g2.gain.exponentialRampToValueAtTime(0.001,t+BEAT*0.45);
        o2.connect(g2);g2.connect(musicGain);o2.start(t);o2.stop(t+BEAT*0.5);
      }
      step++;
    }catch(e){}
  },interval);
}

function stopMusic(){
  try{if(musicTimer){clearInterval(musicTimer);musicTimer=null;}}catch(e){}
  try{if(musicGain){musicGain.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+0.1);}}catch(e){}
}

function sfx(name){
  if(!ctx)init();if(!ctx)return;
  try{
    switch(name){
      case 'shotgun':
        osc('sine',60,0.3,0.9);osc('sine',40,0.4,0.7);
        var f=filter('bandpass',1200,1.5);noise(0.15,0.8,f);
        osc('square',3000,0.02,0.3);osc('square',1500,0.015,0.25);
        break;
      case 'plasma':
        sweep('sawtooth',800,100,0.2,0.5);
        var f2=filter('bandpass',600,8);osc('sawtooth',600,0.25,0.4,f2);
        break;
      case 'rail':
        noise(0.08,0.9);sweep('sawtooth',4000,200,0.15,0.6);
        osc('sine',35,0.8,0.8);noise(0.5,0.3);
        break;
      case 'hit':
        osc('square',2400,0.03,0.4);osc('triangle',4800,0.02,0.2);
        break;
      case 'kill':
        osc('sawtooth',200,0.15,0.5);osc('sawtooth',300,0.12,0.4);
        osc('sawtooth',400,0.1,0.3);noise(0.2,0.5);
        break;
      case 'explode':
        osc('sine',50,0.6,1.0);sweep('sine',80,20,0.5,0.8);
        var f3=filter('lowpass',600,2);noise(0.6,0.7,f3);
        break;
      case 'dash':
        var f4=filter('bandpass',2000,1);
        try{var o=ctx.createOscillator(),g=ctx.createGain(),bp=ctx.createBiquadFilter();
        bp.type='bandpass';bp.frequency.value=3000;bp.Q.value=2;
        bp.frequency.exponentialRampToValueAtTime(500,ctx.currentTime+0.2);
        g.gain.value=0.4;g.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+0.2);
        o.type='sawtooth';o.frequency.value=200;o.connect(bp);bp.connect(g);g.connect(master);
        o.start();o.stop(ctx.currentTime+0.25);}catch(e){}
        noise(0.2,0.3);
        break;
      case 'door':
        try{var o=ctx.createOscillator(),g=ctx.createGain();
        o.type='sawtooth';o.frequency.value=80;o.frequency.linearRampToValueAtTime(120,ctx.currentTime+0.6);
        g.gain.value=0.4;g.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+0.7);
        var lp=filter('lowpass',300,3);o.connect(g);g.connect(lp);o.start();o.stop(ctx.currentTime+0.7);
        noise(0.6,0.15);}catch(e){}
        break;
      case 'pickup':
        var notes=[523,659,784,1047];
        for(var i=0;i<notes.length;i++){
          try{(function(n,d){setTimeout(function(){osc('square',n,0.1,0.3);},d);})(notes[i],i*60);}catch(e){}
        }
        break;
      case 'keycard':
        osc('sawtooth',330,0.4,0.4);osc('sawtooth',415,0.4,0.35);osc('sawtooth',495,0.5,0.3);
        osc('square',660,0.3,0.2);
        break;
      case 'hurt':
        osc('sawtooth',80,0.15,0.6);noise(0.1,0.4);
        break;
      case 'locked':
        osc('square',220,0.08,0.4);
        try{setTimeout(function(){osc('square',180,0.08,0.4);},120);}catch(e){}
        break;
      case 'boss':
        osc('sawtooth',55,1.2,0.7);osc('sawtooth',55.5,1.2,0.5);
        osc('square',110,1.0,0.3);osc('sawtooth',82.5,1.1,0.4);
        break;
      case 'victory':
        osc('sawtooth',262,0.8,0.4);osc('sawtooth',330,0.8,0.35);
        osc('sawtooth',392,0.9,0.3);osc('square',523,0.7,0.25);
        osc('sine',131,1.0,0.5);
        break;
    }
  }catch(e){}
}

window.ApexAudio={init:init,setMuted:setMuted,isMuted:isMuted,setBossMode:setBossMode,startMusic:startMusic,stopMusic:stopMusic,sfx:sfx};
})();