use super::super::http::{respond_error, respond_json};
use crate::models::{model_variants_json_payload, show_model_variants_with_progress};
use url::form_urlencoded;

pub(super) async fn handle(stream: &mut tokio::net::TcpStream, path: &str) -> anyhow::Result<()> {
    let model_ref = match parse_request(path) {
        Ok(model_ref) => model_ref,
        Err(message) => return respond_error(stream, 400, &message).await,
    };

    match show_model_variants_with_progress(&model_ref, |_| {}).await {
        Ok(Some(variants)) => {
            let response = model_variants_json_payload(&model_ref, &variants);
            respond_json(stream, 200, &response).await
        }
        Ok(None) => {
            respond_error(
                stream,
                404,
                "Model ref is not a Hugging Face repo that supports variant listing",
            )
            .await
        }
        Err(err) => respond_error(stream, 502, &format!("Variant listing failed: {err}")).await,
    }
}

fn parse_request(path: &str) -> Result<String, String> {
    let mut model_ref = None;
    if let Some((_, raw_query)) = path.split_once('?') {
        for (key, value) in form_urlencoded::parse(raw_query.as_bytes()) {
            if key == "model_ref" {
                model_ref = Some(value);
            }
        }
    }

    let model_ref = model_ref
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "Missing required 'model_ref' query parameter".to_string())?
        .to_string();

    Ok(model_ref)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_request_requires_model_ref() {
        let err = parse_request("/api/model-variants").unwrap_err();
        assert_eq!(err, "Missing required 'model_ref' query parameter");
    }

    #[test]
    fn parse_request_decodes_model_ref() {
        let model_ref =
            parse_request("/api/model-variants?model_ref=orcarouter%2FQwen3.8-27B-Uncensored-MLX")
                .unwrap();
        assert_eq!(model_ref, "orcarouter/Qwen3.8-27B-Uncensored-MLX");
    }
}
