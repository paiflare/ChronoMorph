() => {
  document.body.classList.add("dark");
  if (window.chronoEvents) return;
  window.chronoEvents = true;
  const find = id => document.querySelector(id);
  const write = (node,value) => {
    if (!node) return;
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(node),"value").set.call(node,value);
    node.dispatchEvent(new Event("input",{bubbles:true}));
  };
  const escape = value => String(value).replace(/[&<>"']/g, c =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  let selected=0, previous="", expanded=false, ownValue="";
  function draw(force=false) {
    const desk=find("#style-desk"), field=find("#seq-state textarea");
    const library=find("#seq-library textarea"), plan=find("#sequence .plan");
    if(!desk || !field?.value || !library?.value || !plan) return;
    const multi=!!document.querySelectorAll("#workflow input")[1]?.checked;
    const fps=Number(plan.dataset.fps), count=Number(plan.dataset.count);
    const signature=[multi,count,fps,library.value].join("|");
    if(!force && desk.firstChild && previous===signature && field.value===ownValue) return;
    if(field.value!==ownValue || !multi) selected=0;
    previous=signature;
    ownValue=field.value;
    const state=JSON.parse(ownValue), {points,styles}=state;
    const {labels,prompts,negatives,files,resolved,previews}=JSON.parse(library.value);
    const [time,key]=points[selected], options=styles[key] || {};
    const save=(refresh=true)=>{
      ownValue=JSON.stringify(state);
      write(field,ownValue);
      if(refresh) draw(true);
    };
    const seconds=n=>Number(n.toFixed(5));
    const end=seconds((count-1)/fps);
    const low=selected ? seconds((Math.floor(points[selected-1][0]*fps+0.0001)+1)/fps):0;
    const high=selected ? Math.min(end,points[selected+1] ?
      seconds((Math.ceil(points[selected+1][0]*fps-0.0001)-1)/fps):end):0;
    const choices=Object.keys(labels);
    const timing=multi ? `
      <div class="steps">${points.map(([t,k],i)=>`
        <button type="button" data-point="${i}" aria-pressed="${selected===i}">
          <small>${i+1}　·　${t} с ${t>=count/fps?"⚠":""}</small>${escape(labels[k]||k)}
        </button>`).join("")}
        <button type="button" id="more-point">＋ Добавить стиль</button>
      </div>
      <div class="timing">
        <label>Время, с <input type="number" id="at-time" step="any" min="${low}" max="${high}" value="${time}" ${!selected?"disabled":""}></label>
        <input aria-label="Переместить точку по кадрам" type="range" min="0" max="${count-1}" value="${Math.round(time*fps)}" ${!selected || low>high?"disabled":""}>
        <small>${end} с</small>
        <button type="button" id="remove-point" ${points.length===1?"disabled":""}>Удалить</button>
      </div>
      <small id="point-note" role="status">${points.length===1?"Добавьте стиль, чтобы создать переход.":selected?"Укажите, когда переход к этому стилю завершится.":"Начало закреплено на 0 с. Выберите карточку ниже, чтобы сменить стиль."}</small>`:"";
    desk.innerHTML=timing+`
      <div class="desk-heading">${multi?"Стиль точки "+(selected+1):"Стиль видео"} <small>Превью стилей</small></div>
      <div id="looks">${choices.map(k=>`
        <label><input type="radio" name="studio-look" value="${escape(k)}" ${key===k?"checked":""}>
        ${previews[k]?`<img alt="" src="${escape(previews[k])}">`:'<em>Нет превью</em>'}
        <span>${escape(labels[k])}<small>${resolved[k]?"LoRA":"Без LoRA"}</small></span></label>`).join("")}</div>
      <details ${expanded?"open":""}><summary>Промпты и LoRA　·　${escape(labels[key]||key)}</summary>
        <small>Настройки действуют на все точки этого стиля. Пустое поле оставляет стандартный текст.</small>
        <div class="pair">
          <label>Стилевой Prompt<textarea rows="2" data-opt="prompt" placeholder="${escape(prompts[key]||"")}">${escape(options.prompt||"")}</textarea></label>
          <label>Negative prompt · что исключить<textarea rows="2" data-opt="negative" placeholder="${escape(negatives[key]||"blurry, low quality, watermark")}">${escape(options.negative||"")}</textarea></label>
          <label>Файл LoRA<select data-opt="file"><option value="auto">Авто · ${escape(resolved[key]?.split("/").pop()||"веса не найдены")}</option>
          ${files.map(f=>`<option value="${escape(f)}" ${options.file===f?"selected":""}>${escape(f.replace("data/styles/",""))}</option>`).join("")}</select></label>
          <label>Вес LoRA · только AnimateDiff<input type="number" min="0" max="2" step="0.05" data-opt="weight" value="${escape(options.weight??1)}"></label>
        </div>
        <small id="combined"></small>
        <button type="button" id="clear-style">Сбросить настройки стиля</button>
      </details>`;
    const q=s=>desk.querySelector(s);
    q("details").ontoggle=e=>{expanded=e.target.open};
    const preview=()=>{
      q("#combined").textContent="Prompt · "+[q("[data-opt=prompt]").value.trim()||prompts[key],find("#scene textarea")?.value.trim()].filter(Boolean).join(", ");
    };
    preview();
    if(find("#scene textarea")) find("#scene textarea").oninput=preview;
    q("#clear-style").onclick=()=>{delete styles[key];save()};
    desk.querySelectorAll("[data-opt]").forEach(node=>{
      node.oninput=()=>{
        const value=node.type==="number"?Math.max(0,Math.min(2,Number(node.value))):node.value;
        if(!Object.hasOwn(styles,key)) styles[key]={};
        styles[key][node.dataset.opt]=value;
        save(false);
        preview();
      };
      if(node.type==="number") node.onchange=()=>node.value=styles[key]?.weight??1;
    });
    q("#looks").onchange=e=>{
      points[selected][1]=e.target.value;
      save();
      q("#looks input:checked").focus({preventScroll:true});
    };
    if(!multi) return;
    desk.querySelectorAll("[data-point]").forEach(btn=>btn.onclick=()=>{
      selected=Number(btn.dataset.point); draw(true);
      q("[aria-pressed=true]").focus({preventScroll:true});
    });
    q("#remove-point").onclick=()=>{
      points.splice(selected,1);
      points[0][0]=0;
      selected=Math.min(selected,points.length-1);
      save();
    };
    q("#more-point").onclick=()=>{
      // Prefer appending. Once the last frame is taken, split the widest gap.
      let i=points.length, frame=Math.round((points[i-1][0]*fps+count-1)/2);
      if(seconds(frame/fps)<=points[i-1][0]){
        let gap=0;
        for(let j=1;j<points.length;j++){
          const a=points[j-1][0], b=points[j][0], mid=Math.round((a+b)*fps/2);
          if(b-a>gap && a<seconds(mid/fps) && seconds(mid/fps)<b && mid<count){
            gap=b-a; i=j; frame=mid;
          }
        }
        if(!gap){q("#point-note").textContent="Нет свободного кадра. Увеличьте число кадров.";return}
      }
      const other=choices.filter(k=>k!==points[i-1][1] && k!==points[i]?.[1]);
      points.splice(i,0,[seconds(frame/fps),other.find(k=>resolved[k]&&!points.some(p=>p[1]===k))||other.find(k=>resolved[k])||other[0]]);
      selected=i; save();
    };
    const slider=q("input[type=range]"), number=q("#at-time");
    const adjust=t=>{
      if(!selected || low>high) return;
      points[selected][0]=number.value=Math.max(low,Math.min(high,t));
      slider.value=Math.round(number.value*fps);
      q("[aria-pressed=true] small").textContent=(selected+1)+"　·　"+number.value+" с";
    };
    slider.oninput=()=>adjust(seconds(slider.value/fps));
    slider.onchange=()=>save(false);
    number.onchange=()=>{adjust(number.value===""?time:Number(number.value));save(false)};
  }
  setInterval(()=>draw(),200);
  document.addEventListener("click",async e=>{
    const card=e.target.closest("#work-cards button.work");
    if(card){
      const field=find("#work-key textarea") || find("#work-key input");
      if(field && field.value !== card.dataset.key) write(field,card.dataset.key);
      return;
    }
    if(e.target.closest("#present")){
      const area=find("#compare");
      if(document.fullscreenElement) await document.exitFullscreen();
      else if(area.requestFullscreen) await area.requestFullscreen();
    }
    if(!e.target.closest("#sync")) return;
    const a=find("#source video"), b=find("#target video");
    if(!a || !b){
      const label=e.target.closest("#sync");
      label.textContent="Сначала загрузите оба видео";
      setTimeout(()=>label.textContent="▶　Вместе",2200);
      return;
    }
    if(!a.paused || !b.paused){a.pause();b.pause();return;}
    a.currentTime=b.currentTime=0;
    b.muted=true;
    const end=()=>{a.pause();b.pause();};
    a.onended=b.onended=end;
    try{await Promise.all([a.play(),b.play()]);}catch{end();}
  });
}
