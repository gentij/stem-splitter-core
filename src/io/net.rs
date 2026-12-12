use crate::{error::Result, io::progress::emit_download_progress};
use reqwest::blocking::Client;
use std::{
    io::{Read, Write},
    path::Path,
    time::Duration,
};
use tempfile::NamedTempFile;

pub fn http_client() -> Client {
    Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(60 * 60))
        .build()
        .expect("reqwest client build failed")
}

pub fn download_with_progress(client: &Client, url: &str, dest: &Path) -> Result<()> {
    let parent = dest
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut tmp = NamedTempFile::new_in(parent)?;
    download_to_writer(client, url, tmp.as_file_mut())?;
    tmp.persist(dest).map_err(|err| err.error)?;
    Ok(())
}

pub(crate) fn download_to_writer(client: &Client, url: &str, mut writer: impl Write) -> Result<()> {
    let mut resp = client.get(url).send()?.error_for_status()?; // both now convert automatically

    let total = resp.content_length().unwrap_or(0);

    emit_download_progress(0, total);

    let mut downloaded: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
        downloaded += n as u64;
        emit_download_progress(downloaded, total);
    }
    writer.flush()?;

    emit_download_progress(total.max(downloaded), total.max(downloaded));

    Ok(())
}
