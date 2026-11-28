#[cfg(feature = "client")]
mod irradiance_volume;
#[cfg(feature = "client")]
pub use irradiance_volume::IrradianceVolumeMultipliers;
#[cfg(feature = "client")]
mod lightmap;
mod models;
mod textures;

use bevy::{
	asset::{AssetLoader, LoadContext},
	tasks::ConditionalSendFuture,
};
use bsp::*;
#[cfg(feature = "client")]
use irradiance_volume::load_irradiance_volume;
#[cfg(feature = "client")]
use lightmap::BspLightmap;
use models::{compute_models, finalize_models};
use qmap::QuakeMapEntities;
use textures::EmbeddedTextures;

use crate::{bsp::lighting::AnimatedLightingHandle, *};

pub(crate) struct BspLoadCtx<'a, 'lc: 'a> {
	pub loader: &'a BspLoader,
	pub load_context: &'a mut LoadContext<'lc>,
	pub asset_server: &'a AssetServer,
	pub type_registry: &'a AppTypeRegistry,
	pub data: &'a BspData,
	pub entities: &'a QuakeMapEntities,
}

#[derive(TypePath)]
pub struct BspLoader {
	pub tb_server: TrenchBroomServer,
	pub asset_server: AssetServer,
	pub type_registry: AppTypeRegistry,
}
impl FromWorld for BspLoader {
	fn from_world(world: &mut World) -> Self {
		Self {
			tb_server: world.resource::<TrenchBroomServer>().clone(),
			asset_server: world.resource::<AssetServer>().clone(),
			type_registry: world.resource::<AppTypeRegistry>().clone(),
		}
	}
}

impl AssetLoader for BspLoader {
	type Asset = Bsp;
	type Error = anyhow::Error;
	type Settings = ();

	fn load(
		&self,
		reader: &mut dyn bevy::asset::io::Reader,
		_settings: &Self::Settings,
		load_context: &mut LoadContext,
	) -> impl ConditionalSendFuture<Output = Result<Self::Asset, Self::Error>> {
		Box::pin(async move {
			let mut bytes = Vec::new();
			reader.read_to_end(&mut bytes).await?;

			let lit = load_context.read_asset_bytes(load_context.path().path().with_extension("lit")).await.ok();

			let data = BspData::parse(BspParseInput {
				bsp: &bytes,
				lit: lit.as_deref(),
				settings: self.tb_server.config.bsp_parse_settings.clone(),
			})?;

			let fixed_entities_lump = qbsp::util::quake_string_to_utf8(&data.entities, "\\<b>", "\\</b>");

			let quake_util_map =
				quake_util::qmap::parse(&mut io::Cursor::new(fixed_entities_lump)).map_err(|err| anyhow!("Parsing entities: {err}"))?;
			let entities = QuakeMapEntities::from_quake_util(quake_util_map);

			let mut ctx = BspLoadCtx {
				loader: self,
				load_context,
				asset_server: &self.asset_server,
				type_registry: &self.type_registry,
				data: &data,
				entities: &entities,
			};

			let embedded_textures = EmbeddedTextures::setup(&mut ctx).await?;

			#[cfg(feature = "client")]
			let lightmap = BspLightmap::compute(&mut ctx)?;
			#[cfg(not(feature = "client"))]
			let lightmap = None;

			let models = compute_models(&mut ctx, &lightmap, &embedded_textures).await;
			let embedded_textures = embedded_textures.finalize(&mut ctx);

			let bsp_models = finalize_models(&mut ctx, models)?;

			// HACK: Breaks BSP2 support
			// #[cfg(feature = "client")]
			// let irradiance_volume = load_irradiance_volume(&mut ctx)?;

			// Inserted directly on each mesh entity rather than waiting for `BspLightingPlugin::insert_animated_lightmaps`,
			// so that the `Lightmap` is present before Bevy first specializes the mesh's pipeline.
			// Bevy doesn't re-specialize on `Changed<Lightmap>`, so a late insert can leave the mesh unlit.
			#[cfg(feature = "client")]
			let lightmap_component = lightmap.as_ref().map(|lm| bevy::pbr::Lightmap {
				image: lm.output.clone(),
				uv_rect: Rect::new(0., 0., 1., 1.),
				bicubic_sampling: self.tb_server.config.bicubic_lightmap_filtering,
			});

			let models = bsp_models
				.iter()
				.enumerate()
				.map(|(model_idx, model)| {
					let mut world = World::new();

					for BspMesh {
						name,
						mesh,
						material,
						lightmap,
					} in model.meshes.iter()
					{
						if self.tb_server.config.auto_remove_textures.contains(name) {
							continue;
						}

						let mut mesh_entity = world.spawn((
							Name::new(name.clone()),
							Transform::default(),
							// TODO: Needed because of lack of `fix_gltf_coordinate_system`?
							// .rotate_y(PI),
							Mesh3d(mesh.clone()),
							GenericMaterial3d(material.clone()),
						));

						if let Some(lightmap) = lightmap {
							mesh_entity.insert(AnimatedLightingHandle(lightmap.clone()));

							#[cfg(feature = "client")]
							if let Some(lightmap_component) = &lightmap_component {
								mesh_entity.insert(lightmap_component.clone());
							}
						}
					}

					load_context.add_labeled_asset(format!("Model{model_idx}"), WorldAsset::new(world))
				})
				.collect();

			let trenchbroom_to_bevy_scale = self.tb_server.config.scale.recip();
			let trenchbroom_to_bevy_mat3 = trenchbroom_to_bevy_scale
				* Mat3 {
					x_axis: Vec3::NEG_Y,
					y_axis: Vec3::Z,
					z_axis: Vec3::NEG_X,
				}
				.transpose();

			Ok(Bsp {
				embedded_textures,
				#[cfg(feature = "client")]
				lightmap: lightmap.map(|lm| lm.animated_lighting),
				#[cfg(feature = "client")]
				irradiance_volume: None,
				raw_models: bsp_models,
				models,

				data: Arc::new(data),
				entities,
				transform: Transform::from_matrix(Mat4::from_mat3(trenchbroom_to_bevy_mat3)),
			})
		})
	}

	fn extensions(&self) -> &[&str] {
		&["bsp"]
	}
}

#[cfg(test)]
mod tests {
	#[allow(unused)]
	use super::*;

	#[cfg(feature = "client")]
	#[test]
	fn bsp_loading() {
		let mut app = App::new();

		// Can't find a better solution than this mess :(
		#[rustfmt::skip]
		app
			.add_plugins((
				AssetPlugin::default(),
				TaskPoolPlugin::default(),
				bevy::time::TimePlugin,
				MaterializePlugin::new(TomlMaterialDeserializer),
				ImagePlugin::default(),
			))
			.init_asset::<Image>()
			.init_asset::<StandardMaterial>()
			.add_plugins(
				CorePlugin(
					TrenchBroomConfig::default()
						.suppress_invalid_entity_definitions(true)
				)
			)
			.init_asset::<AnimatedLighting>()
			.init_asset::<Mesh>()
			.init_asset::<BrushHullsAsset>()
			.init_asset::<BrushesAsset>()
			.init_asset::<WorldAsset>()
			.init_asset::<Bsp>()
			.init_asset_loader::<BspLoader>()
		;

		smol::block_on(async {
			app.world()
				.resource::<AssetServer>()
				.load_builder()
				.load_untyped_async("maps/example.bsp")
				.await
				.unwrap();
		});
	}
}
