"""Run from project root using an existing Python environment with Playwright and Edge."""
import os, sys, tempfile, threading, time, socket
from pathlib import Path
from playwright.sync_api import sync_playwright
import uvicorn

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
dist = root / "dist"
shots = root / "screenshots"
shots.mkdir(exist_ok=True)
errors = []

def exercise(p):
    p.set_default_timeout(15000)
    p.on("console",lambda m: errors.append(m.text) if m.type=="error" else None)
    p.on("pageerror",lambda e: errors.append(str(e)))
    p.on("response",lambda r: errors.append((r.url,r.status)) if r.status>=400 else None)
    p.on("requestfailed",lambda r: errors.append((r.url,r.failure)))
    def capture(name):
        p.wait_for_timeout(450)
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
        p.screenshot(path=str(shots/(name+".png")),full_page=True)
        print(name)
    def click(text):
        p.get_by_text(text,exact=True).first.click()
    def wait(text):
        p.get_by_text(text,exact=False).first.wait_for()
    p.goto(base)
    wait("No activity in this session")
    click("Demo Simulator")
    wait("Run scenario")
    assert p.locator(".choice").count()==8
    for i,band in enumerate(["Low","Critical","High","Critical","High","Medium","Low"]):
        p.locator(".choice").nth(i).click()
        with p.expect_response("**/demo/run",timeout=90000) as response:
            click("Run scenario")
        r=response.value.json()["final_result"]
        wait("Complete")
        wait("What should the security analyst do?")
        assert r["risk_band"]==band and band in p.locator("main").inner_text()
        print(i+1,band,r["exposure"]["potential_unauthorized_exposure_bytes"])
        if i==2:
            assert r["slow_leak_tier"]=="actionable_alert"
            capture("simulator")
            click("Technical details")
            p.locator(".plot svg").first.wait_for()
            click("Technical details")
        if i==4:
            wait("Estimated exposure · Unavailable")
        if i==6:
            wait("Estimated exposure · 0 B")
            assert r["exposure"]["total_transferred_bytes"]>0
    click("Reset session")
    wait("Ready")
    click("Next day")
    wait("Day 1 of")
    p.get_by_label("Replay speed").select_option("250")
    click("Resume")
    wait("Day 3 of")
    click("Pause")
    wait("Paused")
    click("Reset session")
    wait("Ready")
    click("Run scenario")
    wait("Complete")
    click("Show all")
    click("Overview")
    wait("Investigate slow leak →")
    p.get_by_label("Toggle sidebar").click()
    p.get_by_label("Toggle sidebar").click()
    assert p.locator(".recent tbody tr").count()==6
    capture("overview")
    click("Investigate slow leak →")
    wait("Possible slow leak detected")
    assert p.locator(".plot").count()>=2
    wait("First watchlist warning")
    wait("First actionable slow leak alert")
    capture("slow-leak")
    click("Accounts")
    p.get_by_label("Search accounts").fill("9003")
    p.get_by_label("Risk level").select_option("High")
    wait("Activity timeline")
    assert p.locator(".choice").count()==1
    capture("activity")
    click("Review latest alert →")
    wait("Save status")
    group=p.locator("details.related").first
    group.locator("summary").click()
    group.locator("summary").click()
    if not group.evaluate("el=>el.open"):
        group.locator("summary").click()
    assert group.locator("button").count()>1
    target=group.locator("button").nth(1)
    incident=target.inner_text().split("Incident #")[-1].strip()
    target.click()
    p.get_by_role("heading",name="Incident #"+incident,exact=True).wait_for()
    wait("Save status")
    print("Expanded related alerts and selected individual incident")
    p.get_by_label("Search alerts").fill("9003")
    p.get_by_label("Severity").select_option("High")
    p.get_by_label("Status filter").select_option("open")
    wait("Save status")
    assert p.locator(".choice").count()>0
    p.get_by_label("Status filter").select_option("")
    p.get_by_label("Incident status").select_option("investigating")
    p.get_by_label("Analyst notes").fill("Isolated UI test")
    click("Save status")
    wait("updated to investigating")
    click("Approve simulated response")
    wait("Simulated response approved")
    click("Reject recommendation")
    wait("Simulated response rejected")
    wait("Save status")
    capture("alerts")
    assert p.locator("aside a").count() == 4
    click("Overview")
    wait("Recent security alerts")
    p.locator(".recent a").first.click()
    wait("Save status")
    click("Demo Simulator")
    click("Custom Activity")
    def analyze():
        with p.expect_response("**/activity/custom",timeout=90000) as response:
            click("Analyze Activity")
            wait("Analyzing history")
        assert response.value.ok,response.value.text()
        r=response.value.json()
        wait("Activity comparison")
        print("custom",r["risk_band"],r["final_risk_score"],r["slow_leak_tier"],r["exposure"]["potential_unauthorized_exposure_bytes"])
        return r
    normal=analyze()
    assert normal["risk_band"]=="Low"
    for name,value in dict(files=18,usb=5,cloud=9,after_hours=22,size=15).items():
        p.locator(f'[name="{name}"]').fill(str(value))
    p.locator('[name="file_sensitivity"]').select_option("restricted")
    p.locator('[name="destination_trust"]').select_option("untrusted")
    approved=analyze()
    assert approved["exposure"]["potential_unauthorized_exposure_bytes"]==0
    p.locator('[name="approval"]').select_option("unauthorized")
    suspicious=analyze()
    assert suspicious["exposure"]["potential_unauthorized_exposure_bytes"]==15728640
    assert suspicious["risk_band"] in ["High","Critical"]
    p.locator('[name="days"]').fill("10")
    repeated=analyze()
    assert repeated["slow_leak_tier"]=="actionable_alert"
    wait("First actionable slow leak alert")
    assert p.locator("table tbody tr").first.inner_text().split()==["Files","2.0","18.0"]
    print("Repeated activity reached actionable tier. Recorded file means 2.0 vs 18.0")
    capture("custom")
    p.set_viewport_size({"width":390,"height":844})
    capture("custom-mobile")
    p.set_viewport_size({"width":1440,"height":960})
    click("Show all")
    for width in [768,390]:
        p.set_viewport_size({"width":width,"height":844})
        for name,path,ready in [("overview","/","Recent security alerts"),("activity","/monitoring","Activity timeline"),("slow-leak","/slow-leak","Cloud file activity"),("alerts","/alerts","Save status"),("simulator","/simulator","Run scenario")]:
            p.goto(base+path)
            wait(ready)
            if width==390: capture(name+"-mobile")
            else: assert p.evaluate("document.documentElement.scrollWidth <= innerWidth"),name
    p.get_by_label("Open menu").click()
    click("Overview")
    wait("Recent security alerts")
    p.get_by_label("Session",exact=True).fill("empty-test")
    click("Apply")
    wait("No activity in this session")
    click("Show all")
    wait("Recent security alerts")
    print("errors",errors)
    assert not errors
    # Deliberate outage is separate from the clean browser run.
    p.route("**/api/v1/dashboard/summary",lambda route:route.abort())
    p.reload()
    wait("Backend Offline")
    p.unroute("**/api/v1/dashboard/summary")
    click("Retry")
    wait("Recent security alerts")
    print("Offline recovery passed")

with tempfile.TemporaryDirectory() as folder:
    os.environ["SILENTLEAK_DATABASE_URL"]="sqlite:///"+Path(folder,"ui.db").as_posix()
    os.environ["SILENTLEAK_CORS_ORIGINS"]="http://127.0.0.1:5173"
    print("Loading backend")
    from backend.main import app
    from backend.database import engine
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    base="http://127.0.0.1:"+str(sock.getsockname()[1])
    from fastapi.responses import FileResponse,Response
    @app.get("/{path:path}")
    def assets(path:str):
        f=dist/"assets"/Path(path).name if path.startswith("assets/") else dist/"index.html"
        if f.suffix==".js":
            return Response(f.read_text(encoding="utf8").replace("http://127.0.0.1:8000",base),media_type="text/javascript")
        return FileResponse(f)
    server=uvicorn.Server(uvicorn.Config(app,log_level="warning"))
    t=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
    t.start()
    try:
        while not server.started:
            assert t.is_alive()
            time.sleep(.2)
        print("Starting browser")
        with sync_playwright() as playwright:
            browser=playwright.chromium.launch(channel="msedge",headless=True)
            page=browser.new_page(viewport={"width":1440,"height":960})
            page.route("**/*",lambda route: route.continue_() if route.request.url.startswith(base+"/") else route.abort())
            try: exercise(page)
            except Exception:
                print(errors,page.locator("body").inner_text()[:1200])
                raise
            finally: browser.close()
    finally:
        server.should_exit=True
        t.join()
        engine.dispose()

