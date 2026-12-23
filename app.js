const $=s=>document.querySelector(s);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('#nav').classList.contains('open')){$('#menu').click();$('#menu').focus()}});
$('#menu').onclick=()=>$('#menu').setAttribute('aria-expanded',$('#nav').classList.toggle('open'));
$('#nav').onclick=()=>{$('#nav').classList.remove('open');$('#menu').setAttribute('aria-expanded','false')};
const video=$('#movie'),play=$('#play'),center=$('#centerPlay'),range=$('.transport input');
video.controls=false;
let raf;
function updateMovie(){
 const t=video.currentTime;
 range.value=t;
 $('#clock').textContent='0:'+String(Math.floor(t)).padStart(2,'0')+' / 0:14';
}
function loop(){updateMovie();if(!video.paused)raf=requestAnimationFrame(loop)}
function startMovie(){video.play().catch(e=>{if(e.name!=='AbortError'){video.controls=true;center.hidden=true}})}
function toggle(){if(video.paused)startMovie();else video.pause()}
video.onplay=()=>{center.hidden=true;play.textContent='Ⅱ';play.setAttribute('aria-label','Pause');cancelAnimationFrame(raf);loop()};
video.onpause=()=>{cancelAnimationFrame(raf);play.textContent='▶';play.setAttribute('aria-label','Play');updateMovie()};
video.onended=()=>{play.textContent='↻';play.setAttribute('aria-label','Replay');updateMovie()};
video.onseeked=updateMovie;
center.onclick=play.onclick=toggle;
video.onclick=()=>{if(!video.controls)toggle()};
range.oninput=()=>{center.hidden=true;video.currentTime=+range.value;updateMovie()};
$('#sound').onclick=()=>{video.muted=!video.muted};
video.onvolumechange=()=>{$('#sound').setAttribute('aria-label',video.muted?'Unmute audio':'Mute audio');$('#volume').setAttribute('d',video.muted?'M16 9l6 6m0-6-6 6':'M16 8q4 4 0 8m3-11q7 7 0 14')};
$('#expand').onclick=async()=>{
 if(document.fullscreenElement)await document.exitFullscreen();
 else if($('.film').requestFullscreen)await $('.film').requestFullscreen();
 else if(video.webkitEnterFullscreen)video.webkitEnterFullscreen();
};
document.onfullscreenchange=()=>$('#expand').setAttribute('aria-label',document.fullscreenElement?'Exit full screen':'Full screen');
updateMovie();
const tabs=document.querySelectorAll('#results .switch button'),panels=document.querySelectorAll('#scores .panel');
function hint(){const el=$('.panel:not([hidden]) .scroll');$('#more').hidden=el.scrollWidth<=el.clientWidth+1}
tabs.forEach((btn,i)=>btn.onclick=()=>{tabs.forEach((b,j)=>{b.setAttribute('aria-pressed',i===j);panels[j].hidden=i!==j});hint()});
window.addEventListener('resize',hint);hint();

$('#copy').onclick=async function(){
 try{await navigator.clipboard.writeText($('#bib').textContent);this.textContent='Copied ✓'}
 catch{const r=document.createRange();r.selectNodeContents($('#bib'));getSelection().removeAllRanges();getSelection().addRange(r);this.textContent=document.execCommand('copy')?'Copied ✓':'Text selected'}
 setTimeout(()=>this.textContent='Copy BibTeX',2200)
};

const studyTabs = Array.from(document.querySelectorAll('.study-tabs button'));
function selectStudy(active) {
  studyTabs.forEach(tab => {
    const selected = tab === active;
    tab.setAttribute('aria-selected', selected);
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !selected;
  });
}
studyTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectStudy(tab));
  tab.addEventListener('keydown', event => {
    const n = studyTabs.length;
    const next = {ArrowRight:(index+1)%n, ArrowLeft:(index+n-1)%n, Home:0, End:n-1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectStudy(studyTabs[next]);
    studyTabs[next].focus({preventScroll:true});
  });
});
