//! Strataq's desktop window. It shows the same page as a browser would: if a Strataq server already answers on
//! port 8080 the window shows it, otherwise the shell starts one (`node app/src/server/main.ts`) and stops it
//! when the window closes. When another program holds port 8080, the next port that is free or Strataq's is used.
//! The window's own arguments go to the server it starts (`--checkout DIR`, for example).

// No console window on Windows
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

/// Usual port of the Strataq server, the one apps are told to use; the first one the shell tries.
const PORT: u16 = 8080;

/// The server this window started, which it stops on exit.
struct Server(Mutex<Option<Child>>);

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Server(Mutex::new(None)))
        .setup(|app| {
            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Strataq")
                .inner_size(1280.0, 860.0)
                .build()?;
            let handle = app.handle().clone();
            // Starting the server takes a moment; the window shows "Starting Strataq…" meanwhile
            std::thread::spawn(move || match find_or_start_server(&handle) {
                Ok(url) => {
                    let _ = window.navigate(url.parse().expect("the server prints a valid URL"));
                }
                Err(message) => {
                    let _ = window.eval(&format!(
                        "document.getElementById('message').textContent = {:?}",
                        format!("Strataq could not start.\n\n{message}")
                    ));
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the window could not be created");
    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            // The engine notices that the server's pipe closed and shuts down by itself
            if let Some(mut child) = handle.state::<Server>().0.lock().unwrap().take() {
                let _ = child.kill();
            }
        }
    });
}

/// Gets the address of a Strataq server: the one already running, or one this shell starts. Ports from `PORT` up are
/// tried, skipping those held by other programs. (Two windows opened at the same moment can pick the same free port;
/// the second one's server then fails to start, and the window says so.)
fn find_or_start_server(handle: &tauri::AppHandle) -> Result<String, String> {
    let port = (PORT..=u16::MAX)
        .find(|&port| TcpListener::bind((Ipv4Addr::LOCALHOST, port)).is_ok() || is_strataq_running(port))
        .ok_or("Every port from 8080 up is in use.")?;
    if is_strataq_running(port) {
        return Ok(format!("http://127.0.0.1:{port}"));
    }
    let app_dir = find_app_dir(handle.path().resource_dir().ok()).ok_or(
        "The Strataq app folder (with src/server/main.ts) was not found. Keep this program in the Strataq folder, \
        or set STRATAQ_APP_DIR.",
    )?;
    let log_path = std::env::temp_dir().join("strataq-server.log");
    let log = File::create(&log_path).map_err(|e| e.to_string())?;
    let mut command = Command::new(find_node(&app_dir));
    command
        .arg(app_dir.join("src").join("server").join("main.ts"))
        .args(["--port", &port.to_string()])
        .args(std::env::args_os().skip(1))
        .current_dir(&app_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().map_err(|e| {
        format!("Node.js could not be started ({e}). Install Node.js 24 or newer from https://nodejs.org.")
    })?;
    let stdout = child.stdout.take().expect("stdout is piped");
    handle.state::<Server>().0.lock().unwrap().replace(child);

    // The server prints "Strataq is at <url>" once it listens; the rest of its output goes to the log
    let mut lines = BufReader::new(stdout).lines();
    for line in lines.by_ref() {
        let line = line.map_err(|e| e.to_string())?;
        if let Some(found) = line.strip_prefix("Strataq is at ") {
            let found = found.trim().to_string();
            std::thread::spawn(move || lines.for_each(drop));
            return Ok(found);
        }
    }
    let mut details = String::new();
    let _ = File::open(&log_path).and_then(|mut f| f.read_to_string(&mut details));
    Err(format!("The server stopped while starting. Its messages ({}):\n{details}", log_path.display()))
}

/// Returns true if a Strataq server answers on `port`.
fn is_strataq_running(port: u16) -> bool {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(300)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    let mut answer = String::new();
    stream.write_all(request.as_bytes()).is_ok()
        && stream.read_to_string(&mut answer).is_ok()
        && answer.contains("\"server\":\"strataq\"")
}

/// Finds the folder of the Strataq app (the one holding `src/server/main.ts`): `STRATAQ_APP_DIR`, or the folder
/// this program is in or one above it, or such a folder's `app` subfolder, or the `app` folder among an installed
/// program's resources (`resources`; on Linux they are not beside the program).
fn find_app_dir(resources: Option<PathBuf>) -> Option<PathBuf> {
    let is_app = |dir: &Path| dir.join("src").join("server").join("main.ts").is_file();
    if let Some(dir) = std::env::var_os("STRATAQ_APP_DIR").map(PathBuf::from) {
        return is_app(&dir).then_some(dir);
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors()
        .skip(1)
        .flat_map(|dir| [dir.to_path_buf(), dir.join("app")])
        .chain(resources.map(|dir| dir.join("app")))
        .find(|dir| is_app(dir))
}

/// Finds Node.js: a copy beside the app (`app/node/`), or the one on the PATH.
fn find_node(app_dir: &Path) -> PathBuf {
    let name = if cfg!(windows) { "node.exe" } else { "node" };
    let bundled = app_dir.join("node").join(name);
    if bundled.is_file() {
        bundled
    } else {
        PathBuf::from(name)
    }
}
